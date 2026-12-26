"""Reranker: regressão logística que aprende com os seus 👍/👎 a reordenar os candidatos.

O score do cérebro é uma soma com pesos escolhidos à mão (cosseno, cobertura, embeddings,
viés de abertura...). O reranker aprende, com o feedback real, QUANTO cada um desses sinais
vale pra você. Features de cada candidato:
    score, cos, cobertura, embeddings, posição no artigo (abertura), fonte (diálogo /
    conhecimento / memória), tipo de resposta bate (quem→nome, quando→data...), idioma bate,
    tamanho da resposta.
Treino: 👍 = positivo (e os outros candidatos daquela pergunta = negativos fracos),
        👎 = negativo.  SGD + L2, do zero. Só entra em ação com MIN_EXAMPLES votos.
Uso:   score_final = score × (0.6 + 0.8 · p)   → p = 0.5 deixa como está.
"""
import math
import random

MIN_EXAMPLES = 6
TOP_N = 10


def _sigmoid(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


class Reranker:
    def __init__(self, weights=None, n=0):
        self.w = weights or {}
        self.n = n                       # quantos exemplos viu no treino

    @property
    def active(self):
        return self.n >= MIN_EXAMPLES

    def prob(self, feats):
        return _sigmoid(sum(self.w.get(k, 0.0) * v for k, v in feats.items()))

    def train(self, examples, epochs=60, lr=0.3, l2=1e-3, seed=5):
        """examples: [(features, rótulo 0/1, peso)]"""
        rng = random.Random(seed)
        data = list(examples)
        self.w = {}
        for ep in range(epochs):
            rng.shuffle(data)
            rate = lr / (1 + 0.05 * ep)
            for f, y, wt in data:
                g = (self.prob(f) - y) * wt
                for k, v in f.items():
                    self.w[k] = self.w.get(k, 0.0) - rate * (g * v + l2 * self.w.get(k, 0.0))
        self.n = sum(1 for _, _, wt in data if wt >= 1.0)
        return self

    def rerank(self, cands, featurize):
        """Reordena os TOP_N candidatos (featurize(c) → features)."""
        if not self.active or not cands:
            return cands
        head = cands[:TOP_N]
        for c in head:
            p = self.prob(featurize(c))
            c["score"] *= 0.6 + 0.8 * p
            c["rerank"] = round(p, 3)
        head.sort(key=lambda c: c["score"], reverse=True)
        return head + cands[TOP_N:]

    def to_dict(self):
        return {"w": {k: round(v, 5) for k, v in self.w.items()}, "n": self.n}

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(d.get("w"), d.get("n", 0))


def build_examples(brain, feedback_items):
    """Recalcula os candidatos de cada pergunta votada e monta os exemplos de treino."""
    examples = []
    for it in feedback_items:
        q = " ".join(it.get("q", [])) if isinstance(it.get("q"), list) else it.get("q", "")
        q = it.get("pergunta") or q
        if not q:
            continue
        cands, _ = brain._rank(q, [], "", (), rerank=False)
        target = it["a"]
        hit = next((c for c in cands[:TOP_N * 2] if c["text"] == target or target.startswith(c["text"])
                    or c["text"].startswith(target)), None)
        if hit is None:
            continue
        examples.append((brain.features(q, hit), 1 if it["v"] > 0 else 0, 1.0))
        if it["v"] > 0:                  # os outros candidatos daquela pergunta: negativos fracos
            for c in [c for c in cands[:4] if c is not hit][:2]:
                examples.append((brain.features(q, c), 0, 0.3))
    return examples
