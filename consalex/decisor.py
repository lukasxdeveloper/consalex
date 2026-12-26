"""Decisor — o "Sistema 1" do ConsAlex (inspirado na ideia do Jev: decisões tipadas, rápidas).

Não conversa nem planeja: responde perguntas estruturadas com uma DECISÃO + CONFIANÇA.
    decisor.decide("quanto é 12 vezes 8?")
    → {"campo": "intencao", "decisao": "calcular", "confianca": 0.97,
       "alternativas": [["calcular", 0.97], ["pergunta", 0.02], ...]}

Por baixo: regressão logística multiclasse (softmax) treinada do zero com SGD + L2,
sobre features de texto: palavras, pares de palavras, trigramas de caracteres e alguns
sinais (tem número? tem operador? termina com "?"). Sem biblioteca de ML, sem API.

Dados de treino: corpus/decisoes/*.tsv   (uma linha = "campo<TAB>rótulo<TAB>exemplo").
Cada "campo" é uma pergunta diferente que o decisor sabe responder (ex.: intencao).
"""
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from .text import normalize, _WORD_RE

_OP_RE = re.compile(r"[\d)]\s*[-+*/x×÷^%]\s*[\d(]|\b(mais|menos|vezes|dividido|elevado|raiz|porcento|plus|minus|times)\b")


def features(text):
    norm = normalize(text)
    words = _WORD_RE.findall(norm)
    feats = {"bias": 1.0}
    for w in words:
        feats["w:" + w] = 1.0
        padded = f"^{w}$"
        for i in range(len(padded) - 2):
            feats["c:" + padded[i:i + 3]] = 0.3
    for a, b in zip(words, words[1:]):
        feats[f"b:{a}_{b}"] = 1.0
    if words:
        feats["primeira:" + words[0]] = 1.0
    if any(ch.isdigit() for ch in norm):
        feats["sinal:numero"] = 1.0
    if _OP_RE.search(norm):
        feats["sinal:operador"] = 1.0
    if norm.strip().endswith("?"):
        feats["sinal:pergunta"] = 1.0
    feats["sinal:tam_" + ("curto" if len(words) <= 2 else "medio" if len(words) <= 7 else "longo")] = 1.0
    return feats


class _Head:
    """Um classificador softmax para um campo."""

    def __init__(self, labels=(), weights=None):
        self.labels = list(labels)
        self.w = weights or {lab: defaultdict(float) for lab in self.labels}

    def _scores(self, f):
        return {lab: sum(self.w[lab].get(k, 0.0) * v for k, v in f.items()) for lab in self.labels}

    def probs(self, f):
        s = self._scores(f)
        m = max(s.values())
        e = {k: math.exp(v - m) for k, v in s.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}

    def train(self, examples, epochs=40, lr=0.5, l2=1e-4, seed=7):
        rng = random.Random(seed)
        data = [(features(t), lab) for lab, t in examples]
        for ep in range(epochs):
            rng.shuffle(data)
            rate = lr / (1 + ep * 0.15)
            for f, gold in data:
                p = self.probs(f)
                for lab in self.labels:
                    g = p[lab] - (1.0 if lab == gold else 0.0)
                    wl = self.w[lab]
                    for k, v in f.items():
                        wl[k] -= rate * (g * v + l2 * wl.get(k, 0.0))

    def to_dict(self):
        return {"labels": self.labels,
                "w": {lab: {k: round(v, 4) for k, v in ws.items() if abs(v) > 1e-3} for lab, ws in self.w.items()}}

    @classmethod
    def from_dict(cls, d):
        return cls(d["labels"], {lab: dict(ws) for lab, ws in d["w"].items()})


TEMPLATES = {
    "pergunta": ["o que é {a}?", "quem foi {a}?", "me fala sobre {a}", "o que você sabe sobre {a}?",
                 "fale sobre {a}", "quando surgiu {a}?", "onde fica {a}?", "what is {a}?"],
    "resumir": ["resume {a}", "faz um resumo sobre {a}", "resumo de {a}", "me dá um resumo do artigo sobre {a}",
                "resuma o texto sobre {a}", "summarize {a}", "fala tudo sobre {a}", "me conta tudo sobre {a}",
                "fala tudo de {a}", "me conta tudo de {a}", "conta tudo sobre {a}", "tell me everything about {a}"],
    "comparar": ["qual a diferença entre {a} e {b}?", "compare {a} e {b}", "{a} ou {b}?", "{a} vs {b}",
                 "diferença entre {a} e {b}", "compara {a} com {b}"],
    "aprender": ["aprende sobre {a}", "pesquisa sobre {a} na wikipedia", "estuda sobre {a}", "learn about {a}",
                 "vai na wikipedia e aprende sobre {a}", "aprenda o que é {a}"],
    "abrir": ["abrir {a}", "abre o {a}", "abre a {a}", "abrir o {a}", "abrir a {a}", "abre {a}",
              "open {a}", "abre o aplicativo {a}", "abrir o app {a}"],
}


def augment(examples, titles, dialogue_prompts, per_label=40, seed=3):
    """Aumento de dados com o próprio corpus: títulos de documentos encaixados em moldes de
    frase (ele aprende o padrão "compare A e B", não o assunto) e perguntas dos .dlg como
    exemplos de conversa."""
    rng = random.Random(seed)
    titles = [t.split(":")[0].split("(")[0].strip().lower() for t in titles if 2 < len(t) < 40]
    out = list(examples)
    if titles:
        for label, tpls in TEMPLATES.items():
            for _ in range(per_label):
                a, b = rng.sample(titles, 2) if len(titles) > 1 else (titles[0], titles[0])
                out.append((label, rng.choice(tpls).format(a=a, b=b)))
    prompts = [p for p in dialogue_prompts if not p.startswith("__")]
    for p in rng.sample(prompts, min(per_label * 2, len(prompts))):
        out.append(("conversa", p))
    return out


class Decisor:
    def __init__(self, heads=None):
        self.heads = heads or {}

    @staticmethod
    def load_examples(folder):
        """Lê corpus/decisoes/*.tsv → {campo: [(rótulo, texto), ...]}."""
        out = defaultdict(list)
        for path in sorted(Path(folder).glob("*.tsv")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) == 3 and parts[2].strip():
                    out[parts[0].strip()].append((parts[1].strip(), parts[2].strip()))
        return dict(out)

    @classmethod
    def train(cls, examples_by_field, **kw):
        heads = {}
        for field, ex in examples_by_field.items():
            labels = sorted({lab for lab, _ in ex})
            if len(labels) < 2:
                continue
            h = _Head(labels)
            h.train(ex, **kw)
            heads[field] = h
        return cls(heads)

    def decide(self, text, field="intencao"):
        head = self.heads.get(field)
        if head is None:
            return {"campo": field, "decisao": None, "confianca": 0.0, "alternativas": []}
        p = head.probs(features(text))
        ranked = sorted(p.items(), key=lambda kv: -kv[1])
        return {"campo": field, "decisao": ranked[0][0], "confianca": round(ranked[0][1], 3),
                "alternativas": [[k, round(v, 3)] for k, v in ranked[:4]]}

    def accuracy(self, examples, field="intencao"):
        ok = sum(self.decide(t, field)["decisao"] == lab for lab, t in examples)
        return ok / len(examples) if examples else 0.0

    def to_dict(self):
        return {f: h.to_dict() for f, h in self.heads.items()}

    @classmethod
    def from_dict(cls, d):
        return cls({f: _Head.from_dict(h) for f, h in (d or {}).items()})
