"""O cérebro do ConsAlex.

Para cada mensagem, nada de árvore de if/else com respostas prontas:
  1. Detecta o idioma (Naive Bayes treinado).
  2. Recupera candidatos de 3 fontes com BM25:
       - diálogos aprendidos (pergunta parecida → resposta)
       - frases de conhecimento (Wikipedia, textos do corpus)
       - memória (coisas que você me contou antes)
  3. Re-ranqueia cada candidato com um score híbrido:
       0.4 · cos(TF-IDF) + 0.4 · cobertura-IDF + 0.2 · cos(embeddings)  (+ bônus)
     A busca de conhecimento também usa a mensagem anterior como contexto
     (peso 0.35), então "e quando ele nasceu?" funciona depois de "quem foi X?".
  4. Pega o melhor. Se a confiança for baixa, usa o modelo de trigramas
     para *gerar* uma frase nova sobre a palavra mais rara da pergunta.
"""
import random
import re
import time
from collections import Counter
from pathlib import Path

from .bm25 import BM25
from .compact import TextColumn
from .decisor import Decisor
from .facts import FactBase
from .qa import has_type, question_type
from .reranker import Reranker, build_examples
from .spell import Speller
from .langid import LangID
from .ngram import NGram
from .storage import load_bin, load_json, save_json
from .text import normalize, stem, surface_tokens, terms
from .vectors import Embeddings, cosine, cosine_sparse, tfidf_vector

W_COS = 0.40             # cosseno TF-IDF (forma parecida)
W_COVER = 0.40           # cobertura: quanto do "peso" (IDF) da pergunta o candidato contém
W_EMB = 0.20             # embeddings (sentido parecido, mesmo com palavras diferentes)
# Frases de conhecimento são longas: cosseno pune tamanho, então ali pesa mais a cobertura.
W_KNOWLEDGE = (0.25, 0.55)
LEAD_BIAS = 0.6          # frase 0 do documento ×1.6, frase 2 ×1.3, frase 10 ×1.1...
CONTEXT_BOOST = 1.15     # follow-up: a versão com contexto ganha um empurrão
TOPIC_BOOST = 1.5        # follow-up: frases do mesmo documento da última resposta (continuidade)
SHORT_MSG = 3            # mensagens com até 3 termos ("ok", "ui", "kkk")...
SHORT_KNOWLEDGE_MIN = 0.8  # ...só recebem frase de conhecimento se o match for forte
CONTEXT_WEIGHT = 0.35
THRESHOLD = 0.22          # abaixo disso → modo criativo (Markov)
DIALOGUE_MIN = 0.75       # papo precisa de match firme; senão 'vai logo' vira 'tudo bem?'
PART_MIN = 0.40           # cada trecho de mensagem multi-intenção precisa bater isso
MEMORY_MIN = 0.40
KEY_MISS = 0.6
ANSWER_TYPE_HIT = 1.15    # pergunta "quando" e a frase tem data (ou "quem" e tem nome...)
ANSWER_TYPE_MISS = 0.75   # ...e se não tem, desce

UNSURE = {
    "pt": ["Ainda não aprendi direito sobre isso. Meu palpite, gerado do que eu li:",
           "Hmm, não tenho certeza. O que me vem à cabeça é:",
           "Isso tá fora do que eu estudei, mas arrisco:"],
    "en": ["I haven't really learned about that yet. My guess, generated from what I read:",
           "Hmm, not sure. What comes to mind is:",
           "That's outside what I studied, but here's a try:"],
}
TOLD_ME = {"pt": "Você me contou: “{}”", "en": "You told me: “{}”"}


# Não quebra "Project 1.5" no ponto: só pontuação seguida de espaço (ou fim),
# e ponto só se não estiver entre dígitos.
_SEGMENT_RE = re.compile(r"[,;!?]+(?:\s+|$)|(?<!\d)\.(?!\d)(?:\s+|$)")

# Papo curto / gíria: não deve puxar o assunto da mensagem anterior.
_CASUAL_RE = re.compile(
    r"^(?:mano|eae|eai|e a[ií]|salve|fala|oi|ol[aá]|opa|blz|beleza|suave|firmeza|"
    r"kk+|haha+|lol|lmao|rs+|mds|pqp|affs?|ui+|eita|vish|vixe|nossa|ok|okay|tlgd|"
    r"t[aá] ligado|sacou|show|fechou|valeu|obrigad[oa]|thanks|thx|burro|idiota|"
    r"ot[aá]rio|porra|caralho|foda|top|massa|brabo|sinistro|tmj|tamo junto|"
    r"falou|vlw|tmj|uh+h?|hmm+|aha+|boa|dahora|daora|massa|"
    r"fala tudo(?: a[ií])?|me conta tudo|conta tudo)\s*[!?.]*$",
    re.I,
)
_FOLLOWUP_RE = re.compile(
    r"\b(quando|quem|onde|por que|porque|qual|quais|como|ele|ela|isso|aquilo|"
    r"dele|dela|nesse|nessa|desse|dessa|nasceu|criou|lan[cç]ou|morreu|aconteceu|"
    r"when|who|where|why|which|how|he|she|it|that)\b",
    re.I,
)
NO_PART = {
    "pt": "Não achei uma resposta boa sobre “{}”.",
    "en": "I couldn't find a good answer about “{}”.",
}


class Sentences:
    """Frases em colunas: textos num bloco de bytes, documento e parágrafo em arrays de inteiros.
    s[i] devolve {"t", "d", "p"} como antes, sem guardar 140 mil dicionários na memória."""

    def __init__(self, data):
        import array
        if isinstance(data, tuple):             # formato binário: (blob, offs, d, p)
            blob, offs, d, p = data
            self.t = TextColumn(blob, offs)
            self.d, self.p = d, p
            return
        if isinstance(data, dict):
            t, d, p = data["t"], data["d"], data["p"]
        else:                                   # modelo antigo: lista de dicionários
            t, d, p = [s["t"] for s in data], [s["d"] for s in data], [s["p"] for s in data]
        self.t = t
        self.d = array.array("I", d)
        self.p = array.array("I", p)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return {"t": self.t[i], "d": self.d[i], "p": self.p[i]}

    def __iter__(self):
        return (self[i] for i in range(len(self.t)))


class _Safe(dict):
    def __missing__(self, key):
        return "{" + key + "}"


class ConsAlex:
    def __init__(self, model_dir, memory=None, corpus_dir=None, seed=None, feedback=None, autoload=True):
        self.model_dir = Path(model_dir)
        self.corpus_dir = Path(corpus_dir) if corpus_dir else None
        self.memory = memory
        self.feedback = feedback
        self.decisor = None
        self._speller = None
        self._facts = None
        self.rng = random.Random(seed)
        self.ready = False
        self.meta = {}
        self._ng = None
        self._term_cache = {}
        if autoload:
            self.load()

    # ------------------------------------------------------------ carga ---
    def load(self):
        md = self.model_dir
        if not (md / "meta.json").exists():
            self.ready = False
            return False
        self.meta = load_json(md / "meta.json")
        vocab = load_json(md / "vocab.json.gz")
        # idf² dá mais contraste entre palavra-assunto ("pelé", "git") e palavra-função ("o", "que")
        self.idf = {t: v * v for t, v in vocab["idf"].items()}
        self.qwords = vocab.get("qwords", {})
        self.default_idf = max(self.idf.values()) if self.idf else 1.0
        ranked_idf = sorted(self.idf.values())
        self._weak_idf = ranked_idf[int(len(ranked_idf) * 0.04)] if ranked_idf else 0.0
        if (md / "conhecimento.bin").exists():     # formato compacto (dieta de RAM)
            kmeta, arr = load_bin(md / "conhecimento.bin")
            self.docs = kmeta["docs"]
            self.sentences = Sentences((arr["s_blob"], arr["s_offs"], arr["s_d"], arr["s_p"]))
            self.kidx = BM25.from_arrays(kmeta["bm25"], arr, "k_")
            del arr
        else:                                       # modelo antigo (.json.gz)
            k = load_json(md / "conhecimento.json.gz")
            self.docs, self.sentences = k["docs"], Sentences(k["sentences"])
            self.kidx = BM25.from_dict(k["bm25"])
            del k
        d = load_json(md / "dialogos.json.gz")
        self.dialogues, self.prompts = d["dialogues"], d["prompts"]
        self.special = d.get("special", {})
        self.didx = BM25.from_dict(d["bm25"])
        self._ng = None          # n-gramas (arquivo grande): carrega só no modo criativo
        db = self.meta.get("ngram_db")          # n-gramas em SQLite (consulta sob demanda)
        self._ngram_path = md / db if db and (md / db).exists() else md / "ngram.json.gz"
        self.emb = Embeddings.from_dict(load_json(md / "embeddings.json.gz"))
        self.lid = LangID.from_dict(load_json(md / "idioma.json.gz"))
        dec = load_json(md / "decisor.json.gz")
        self.decisor = Decisor.from_dict(dec) if dec else None
        self._speller = None                 # carrega na 1ª palavra desconhecida
        self._facts = None                   # base de fatos: carrega na 1ª pergunta direta
        self._reranker = None                # aprende com 👍/👎 (model/reranker.json.gz)
        self._reranker_path = md / "reranker.json.gz"
        self._facts_path = md / "fatos.json.gz"
        self._spell_path = md / "ortografia.json.gz"
        self._title_terms = [terms(doc["title"]) for doc in self.docs]
        # posição de cada frase dentro do seu documento (0 = primeira)
        import array
        self._pos, self._doc_start, last, start = array.array("I"), {}, None, 0
        for i, d in enumerate(self.sentences.d):    # só os ids (não decodifica o texto)
            if d != last:
                last, start = d, i
                self._doc_start.setdefault(d, i)
            self._pos.append(i - start)
        # título → documentos (pra puxar a abertura do artigo certo, mesmo se for longa)
        self._title_docs = {}
        for di, doc in enumerate(self.docs):
            self._title_docs.setdefault(doc["title"], []).append(di)
        self._title_index = {}
        for di, tt in enumerate(self._title_terms):
            for t in set(tt):
                self._title_index.setdefault(t, []).append(di)
        self.ready = True
        return True

    @property
    def facts(self):
        if self._facts is None:
            path = getattr(self, "_facts_path", None)
            self._facts = FactBase.from_dict(load_json(path) if path else None)
        return self._facts

    def spell(self, text):
        """Corrige erros de digitação pelo vocabulário do modelo. → (texto, [(errado, certo)])."""
        if self._speller is None:
            vocab = load_json(self._spell_path) if getattr(self, "_spell_path", None) else None
            self._speller = Speller(vocab or {})
        return self._speller.correct(text)

    @property
    def ng(self):
        if self._ng is None:
            path = getattr(self, "_ngram_path", None)
            if path and path.exists() and path.suffix == ".db":
                self._ng = NGram.open_db(path)
            elif path and path.exists():
                self._ng = NGram.from_dict(load_json(path))
            else:
                self._ng = NGram()
        return self._ng

    @ng.setter
    def ng(self, value):
        self._ng = value

    def _terms(self, text):
        """terms() com cache: a mesma frase é tokenizada várias vezes na hora de pontuar."""
        c = self._term_cache.get(text)
        if c is None:
            if len(self._term_cache) > 8000:
                self._term_cache.clear()
            c = self._term_cache[text] = terms(text)
        return c

    def _is_casual(self, text, q_terms):
        t = text.strip()
        if _CASUAL_RE.match(t):
            return True
        if len(q_terms) <= SHORT_MSG and not _FOLLOWUP_RE.search(t) and not t.endswith("?"):
            # "mano", "kkkk": papo, não follow-up. "Pelé?" é pergunta e não entra aqui.
            # Só trata como casual se nenhuma palavra for bem específica do vocabulário.
            if q_terms and max((self.idf.get(t, 0.0) for t in q_terms), default=0.0) < getattr(self, "_weak_idf", 0) * 3:
                return True
        return False

    def _message_lang(self, text, prev_user=""):
        """Idioma da resposta: sessão/pt no texto curto ou ambíguo; não troca pra inglês
        só porque a frase tem 'bot' ou 'grok'."""
        lang, conf = self.lid.predict(text) if self.ready else ("pt", 0.0)
        session = "pt"
        if prev_user:
            sl, sc = self.lid.predict(prev_user)
            if sc >= 0.85:
                session = sl
        n = len(self._terms(text))
        has_pt = bool(re.search(
            r"\b(abrir|abre|vai|logo|cad[eê]|anda|ent[aã]o|pra|pro|voc[eê]|n[aã]o|fala|"
            r"sobre|me|um|uma|o|a|de|do|da|que|eu|tu|mano|eae|tlgd)\b", text, re.I))
        # curto, pouca certeza, ou mistura com palavra PT: fica no idioma da conversa (padrão: pt)
        if n <= SHORT_MSG or conf < 0.85 or (lang == "en" and has_pt):
            return session, max(conf, 0.6)
        return lang, conf

    def _use_context(self, text, q_terms, prev_terms):
        if not prev_terms or self._is_casual(text, q_terms):
            return False
        # mudou de assunto: a mensagem atual tem termo forte que não estava no turno anterior
        content = [t for t in q_terms
                   if self.idf.get(t, 0.0) > getattr(self, "_weak_idf", 0) * 2
                   and self.qwords.get(t, 1.0) > 0.5]
        if content and all(t not in prev_terms for t in content) and not _FOLLOWUP_RE.search(text):
            return False
        return True

    # ---------------------------------------------------------- scoring ---
    def _vec(self, t):
        return tfidf_vector(t, self.idf, self.default_idf)

    def _evec(self, t):
        return self.emb.sentence_vector(t, self.idf)

    def _query(self, weights, main=None):
        """Prepara a consulta uma vez: vetor TF-IDF, vetor denso e massa de IDF.
        main: termos da mensagem atual (o termo-chave sai só deles, nunca do contexto)."""
        weights = dict(Counter(weights)) if not isinstance(weights, dict) else weights
        idf = lambda t: self.idf.get(t, self.default_idf)
        main = list(dict.fromkeys(main)) if main is not None else [t for t, w in weights.items() if w >= 1]
        # termo-chave: o mais informativo da mensagem atual (descontando palavras de pergunta)
        known = [t for t in main if t in self.idf]      # palavra desconhecida não pode ser exigida
        # empate (corpus pequeno): a palavra mais longa costuma ser a de conteúdo
        key = max(known, key=lambda t: (round(idf(t) * self.qwords.get(t, 1.0), 3), len(t))) if known else None
        return {"w": weights, "v": self._vec(weights), "e": self._evec(main), "key": key,
                "mass": sum(w * idf(t) for t, w in weights.items()) or 1.0}

    def _score(self, q, cand_terms, symmetric=False, use_key=True, weights=(W_COS, W_COVER), use_emb=True):
        """symmetric=True (diálogos): a pergunta aprendida também precisa estar coberta pela sua.
        Pergunta↔pergunta é paráfrase (simétrico); pergunta→frase de conhecimento não é."""
        cset = set(cand_terms)
        idf = self.idf.get
        cover = sum(w * idf(t, self.default_idf) for t, w in q["w"].items() if t in cset) / q["mass"]
        if symmetric and cset:
            back = sum(idf(t, self.default_idf) for t in cset if t in q["w"])
            cover = min(cover, back / sum(idf(t, self.default_idf) for t in cset))
        # TF binário no candidato: repetir a palavra numa frase curta não a torna mais relevante
        w_cos, w_cover = weights
        s = w_cos * cosine_sparse(q["v"], self._vec(dict.fromkeys(cset, 1))) + w_cover * cover
        if use_emb and q["e"] is not None:
            ce = self._evec(cand_terms)
            if ce is not None:
                # embeddings de frases aleatórias já têm cosseno ~0.25: só conta o excesso
                s += W_EMB * max(0.0, (cosine(q["e"], ce) - 0.25) / 0.75)
        if use_key and q["key"] and q["key"] not in cset:
            s *= KEY_MISS             # não fala do assunto principal da pergunta
        return s

    @staticmethod
    def _lang_factor(cand_lang, lang, conf):
        return 0.7 if conf > 0.75 and cand_lang != lang else 1.0

    def _fill(self, answer):
        now = time.localtime()
        return answer.format_map(_Safe(
            hora=time.strftime("%H:%M", now), data=time.strftime("%d/%m/%Y", now),
            n_frases=len(self.sentences), n_docs=len(self.docs), n_dialogos=len(self.dialogues)))

    # -------------------------------------------------------- candidatos ---
    def _dialogue_candidates(self, q_terms, q, lang, conf, recent):
        best = {}
        for pid, _ in self.didx.search(q_terms, 30):
            p = self.prompts[pid]
            g = p["g"]
            pt = self._terms(p["q"])
            if pt == list(q_terms):
                # pergunta idêntica a uma do diálogo ("tudo bem?", "hello"): vale em qualquer idioma
                # e ganha de frase de artigo que só tem as mesmas palavras ("bem" na economia)
                s = 1.6
            else:
                s = self._score(q, pt, symmetric=True, use_emb=False) * self._lang_factor(self.dialogues[g]["lang"], lang, conf)
            if s > best.get(g, (0, None))[0]:
                best[g] = (s, p["q"])
        out = []
        for g, (s, q) in best.items():
            answers = [self._fill(a) for a in self.dialogues[g]["answers"]]
            fresh = [a for a in answers if a not in recent]
            if not fresh:                       # já usei todas: vale, mas com penalidade
                fresh, s = answers, s * 0.85
            out.append({"score": s, "text": self.rng.choice(fresh), "source": "dialogo",
                        "refs": [], "match": q})
        return out

    def _knowledge_candidates(self, q_terms, prev_terms, lang, conf, recent, last_refs=(), qtype=None):
        base = Counter()
        for t in q_terms:
            base[t] += self.qwords.get(t, 1.0)
        queries, subject = [dict(base)], []
        if prev_terms:
            # Versão com contexto (mensagem anterior) pra follow-ups tipo "e quando ele nasceu?".
            # Cada frase fica com a melhor das duas notas. Se a pergunta atual não tem assunto
            # forte (só "quando", "ele", "nasceu"), o assunto anterior pesa bem mais.
            # "fraca" = nenhuma palavra da pergunta atual está entre as ~96% mais específicas do vocabulário
            strength = max((self.idf.get(t, 0.0) * self.qwords.get(t, 1.0) for t in q_terms), default=0.0)
            weak = strength < self._weak_idf
            prev_key_idf = max((self.idf.get(t, 0.0) for t in prev_terms), default=0.0)
            # pergunta fraca: o sujeito dela é o assunto anterior ("ele" = Santos Dumont)
            subject = [t for t in dict.fromkeys(prev_terms)
                       if weak and self.idf.get(t, 0.0) >= 0.5 * prev_key_idf]
            cw = 1.0 if weak else CONTEXT_WEIGHT
            ctx = Counter(base)
            for t in prev_terms:
                ctx[t] += cw * self.qwords.get(t, 1.0)
            queries.append(dict(ctx))
        topic_docs = {di for title in last_refs for di in self._title_docs.get(title, ())}
        qset = set(q_terms)
        best = {}
        for with_ctx, weights in enumerate(queries):
            kq = self._query(weights, main=q_terms)
            key_idf = self.idf.get(kq["key"], 0.0) if kq["key"] else 0.0
            # termos que importam de verdade na pergunta atual (≥ 15% do peso do termo-chave)
            content = [t for t in dict.fromkeys(q_terms)
                       if base[t] >= 1 and self.idf.get(t, 0.0) >= 0.15 * key_idf]
            if with_ctx:
                content += [t for t in subject if t not in content]
            pool = [sid for sid, _ in self.kidx.search(weights, 60)]
            if with_ctx and topic_docs:
                # dentro do documento do assunto anterior, toda frase com os termos atuais é candidata
                for t in content:
                    pool += [sid for sid in self.kidx.docs_of(t)
                             if self.sentences.d[sid] in topic_docs]
            if kq["key"]:
                for di in self._title_index.get(kq["key"], [])[:12]:
                    start = self._doc_start.get(di)
                    if start is not None:
                        pool += [sid for sid in range(start, min(start + 3, len(self.sentences)))
                                 if self.sentences.d[sid] == di]
            # 1ª passada sem embeddings (barato); os melhores ganham o cosseno denso depois
            key_titles = {di for di, tt in enumerate(self._title_terms) if kq["key"] and kq["key"] in tt} if kq["key"] else set()
            for sid in dict.fromkeys(pool):
                sent = self.sentences[sid]
                doc = self.docs[sent["d"]]
                st = self._terms(sent["t"])
                title = self._title_terms[sent["d"]]
                s = self._score(kq, st + title, weights=W_KNOWLEDGE, use_emb=False)
                cset = set(st) | set(title)
                content_mass = sum(self.idf.get(t, 0.0) for t in content) or 1.0
                covered = sum(self.idf.get(t, 0.0) for t in content if t in cset) / content_mass
                if covered >= 0.75:             # fala do que foi perguntado: bônus de "definição"
                    pos = self._pos[sid]
                    # viés de abertura: o começo do texto costuma resumir/definir o assunto
                    s *= 1 + LEAD_BIAS / (1 + pos / 2)
                    if pos <= 3 and kq["key"] in st[:2]:
                        s *= 1.25               # "X é ..." logo no começo — frase que define
                    if content and all(t in title for t in content):
                        s *= 1.2                # o documento É sobre o assunto da pergunta
                if key_titles:
                    if sent["d"] in key_titles:
                        s *= 1.35               # o artigo é sobre o termo-chave
                    else:
                        s *= 0.55               # outro artigo só citou o termo (ex.: o README)
                s *= self._lang_factor(doc["lang"], lang, conf)
                if with_ctx:
                    s *= CONTEXT_BOOST
                    if doc["title"] in last_refs:
                        s *= TOPIC_BOOST        # continua no assunto da resposta anterior
                if s > best.get(sid, (0.0, None))[0]:
                    best[sid] = (s, kq)
        # embeddings só nos 25 melhores, depois das duas consultas (com/sem contexto)
        top_sids = sorted(best, key=lambda i: -best[i][0])[:25]
        for sid in top_sids:
            s, kq = best[sid]
            sent = self.sentences[sid]
            st = self._terms(sent["t"])
            title = self._title_terms[sent["d"]]
            emb = self._score(kq, st + title, weights=(0, 0), use_key=False, use_emb=True)  # só W_EMB
            best[sid] = (s + emb, kq)
        out = []
        for sid, (s, kq) in best.items():
            sent = self.sentences[sid]
            doc = self.docs[sent["d"]]
            text = sent["t"]
            nxt = self.sentences[sid + 1] if sid + 1 < len(self.sentences) else None
            if nxt and nxt["d"] == sent["d"] and nxt["p"] == sent["p"] and len(text.split()) < 45:
                # frase curta de changelog: junta a seguinte do mesmo parágrafo, mesmo sem score alto
                short = len(text.split()) < 20
                nxt_sc = self._score(kq, self._terms(nxt["t"]) + self._title_terms[sent["d"]], weights=W_KNOWLEDGE, use_emb=False)
                if short or nxt_sc >= 0.5 * s:
                    text += " " + nxt["t"]
                    nxt2 = self.sentences[sid + 2] if sid + 2 < len(self.sentences) else None
                    if short and nxt2 and nxt2["d"] == sent["d"] and nxt2["p"] == sent["p"] and len(text.split()) < 45:
                        text += " " + nxt2["t"]
            if text in recent:
                continue
            if qtype:
                # quem/quando/onde/quanto: a frase precisa TER algo do tipo pedido (nome, data...)
                s *= ANSWER_TYPE_HIT if has_type(sent["t"], qtype, q_terms) else ANSWER_TYPE_MISS
            out.append({"score": s, "text": text, "source": "conhecimento", "refs": [doc["title"]],
                        "match": doc["title"], "sid": sid, "frase": sent["t"]})
        return out

    def _memory_candidates(self, text, q_terms, q, lang):
        if not self.memory:
            return []
        out = []
        for item, _ in self.memory.search(q_terms, 5):
            if item["text"].strip().lower() == text.strip().lower():
                continue
            # memórias têm palavras que o modelo ainda não viu (IDF empatado): sem regra do termo-chave
            s = self._score(q, self._terms(item["text"]), use_key=False, use_emb=False)
            if s >= MEMORY_MIN:
                out.append({"score": s, "text": TOLD_ME.get(lang, TOLD_ME["pt"]).format(item["text"]),
                            "source": "memoria", "refs": ["memória"], "match": item["text"]})
        return out

    # ------------------------------------------------------------ reply ---
    def features(self, text, c):
        """Features de um candidato pro reranker (todas entre ~0 e 1)."""
        q_terms = self._terms(text)
        q = self._query(q_terms)
        ct = self._terms(c["text"])
        f = {"bias": 1.0, "score": min(c["score"], 2.0) / 2,
             "cos": self._score(q, ct, weights=(1, 0), use_key=False, use_emb=False),
             "cover": self._score(q, ct, weights=(0, 1), use_key=False, use_emb=False),
             "emb": self._score(q, ct, weights=(0, 0), use_key=False) / W_EMB,
             "src_" + c.get("source", "?"): 1.0,
             "curta": 1.0 if len(c["text"].split()) < 8 else 0.0,
             "longa": min(len(c["text"].split()), 80) / 80}
        if "sid" in c:
            f["abertura"] = 1 / (1 + self._pos[c["sid"]] / 2)
        qtype = question_type(text)
        if qtype:
            f["tipo_ok"] = 1.0 if has_type(c.get("frase") or c["text"], qtype, q_terms) else 0.0
        f["idioma_ok"] = 1.0 if self.lid.predict(c["text"][:300])[0] == self.lid.predict(text)[0] else 0.0
        return f

    @property
    def reranker(self):
        if getattr(self, "_reranker", None) is None:
            path = getattr(self, "_reranker_path", None)
            self._reranker = Reranker.from_dict(load_json(path) if path else None)
        return self._reranker

    def train_reranker(self, feedback_items, save=True):
        """(Re)treina o reranker com os 👍/👎. Retorna quantos exemplos usou."""
        examples = build_examples(self, feedback_items)
        rr = Reranker().train(examples) if examples else Reranker()
        self._reranker = rr
        if save and getattr(self, "_reranker_path", None):
            save_json(self._reranker_path, rr.to_dict())
        return rr.n

    def _rank(self, text, history, prev_user, last_refs=(), rerank=True):
        q_terms = self._terms(text)
        lang, conf = self._message_lang(text, prev_user)
        recent = {m["text"] for m in list(history)[-8:] if m.get("role") == "bot"}
        cands = []
        if q_terms:
            q = self._query(q_terms)
            cands += self._dialogue_candidates(q_terms, q, lang, conf, recent)
            # contexto = última mensagem do usuário + título do assunto da última resposta
            prev_terms = self._terms(prev_user) + [t for title in last_refs for t in self._terms(title)]
            if not self._use_context(text, q_terms, prev_terms):
                prev_terms, last_refs = [], ()
            cands += self._knowledge_candidates(q_terms, prev_terms, lang, conf, recent, last_refs,
                                                qtype=question_type(text))
            cands += self._memory_candidates(text, q_terms, q, lang)
        if self.feedback and len(self.feedback):
            for c in cands:                     # 👍/👎 que você deu em respostas parecidas
                c["score"] *= self.feedback.factor(q_terms, c["text"])
        cands.sort(key=lambda c: c["score"], reverse=True)
        if rerank and self.reranker.active:
            cands = self.reranker.rerank(cands, lambda c: self.features(text, c))
        return cands, lang

    def reply(self, text, history=()):
        """history: mensagens anteriores do chat [{role, text}, ...] (sem a atual)."""
        if not self.ready:
            return {"text": "Ainda não fui treinado. Clique em 'Treinar modelo'.", "source": "sistema",
                    "confidence": 0.0, "refs": [], "lang": "pt", "top": []}
        history = list(history)
        prev_user = next((m["text"] for m in reversed(history) if m.get("role") == "user"), "")
        last_bot = next((m for m in reversed(history) if m.get("role") == "bot"), {})
        last_refs = tuple((last_bot.get("meta") or {}).get("refs", []))
        cands, lang = self._rank(text, history, prev_user, last_refs)
        q_now = self._terms(text)
        n_terms = len(q_now)
        casual = self._is_casual(text, q_now)
        followup = bool(_FOLLOWUP_RE.search(text))
        if n_terms <= SHORT_MSG or casual:
            # papo curto não deve virar frase aleatória da Wikipedia
            # (exceto follow-up curto no mesmo assunto: "quem criou?", "quando foi lançado?")
            if casual or not followup:
                cands = [c for c in cands if c["source"] != "conhecimento" or c["score"] >= SHORT_KNOWLEDGE_MIN]
            else:
                cands = [c for c in cands if c["source"] != "conhecimento" or c["score"] >= SHORT_KNOWLEDGE_MIN
                         or (set(c["refs"]) & set(last_refs) and c["score"] >= THRESHOLD)]
        top = [{"score": round(c["score"], 3), "source": c["source"], "match": c["match"]} for c in cands[:3]]
        best_score = cands[0]["score"] if cands else 0.0

        # Mensagem com várias intenções ("oi, quem foi Pelé?"): ranqueia cada trecho
        # separado. Trecho sem match bom vira aviso, em vez de frase de outro assunto.
        parts = [p for p in _SEGMENT_RE.split(text) if self._terms(p)]
        if len(parts) > 1:
            picks = []
            for p in parts:
                # "oi" numa mensagem mista vira saudação, não o aviso de "não achei".
                if self._is_casual(p, self._terms(p)):
                    pc, _ = self._rank(p, history, "", ())
                    if pc and pc[0]["source"] == "dialogo" and pc[0]["score"] >= THRESHOLD:
                        if pc[0]["text"] not in [x["text"] for x in picks]:
                            picks.append(pc[0])
                    continue
                pc, _ = self._rank(p, history, prev_user, last_refs if followup else ())
                if pc:
                    # o termo-chave do trecho precisa aparecer na resposta ou no título
                    key = self._query(self._terms(p), main=self._terms(p))["key"]
                    blob = (pc[0]["text"] + " " + " ".join(pc[0]["refs"])).lower()
                    relevant = (not key) or (key in self._terms(blob)) or any(key in self._terms(r) for r in pc[0]["refs"])
                    if pc[0]["score"] >= PART_MIN and relevant and pc[0]["text"] not in [x["text"] for x in picks]:
                        picks.append(pc[0])
                        continue
                picks.append({"text": NO_PART.get(lang, NO_PART["pt"]).format(p.strip()),
                              "source": "sistema", "score": 0.0, "refs": [], "match": p})
            good = [x for x in picks if x["source"] != "sistema"]
            covers_one = bool(cands) and cands[0]["match"] in [x["match"] for x in good]
            if len(good) >= 1 and (len(good) > 1 or covers_one or (good and good[0]["score"] > best_score + 0.05)):
                return {"text": " ".join(x["text"] for x in picks),
                        "source": "+".join(x["source"] for x in picks),
                        "confidence": round(min(1.0, min((x["score"] for x in good), default=0.0)), 3),
                        "refs": [r for x in good for r in x["refs"]], "lang": lang, "top": top}

        # diálogo frouxo ("vai logo" ≈ "tudo bem?") não deve ganhar da incerteza
        cands = [c for c in cands if c["source"] != "dialogo" or c["score"] >= DIALOGUE_MIN]
        top = [{"score": round(c["score"], 3), "source": c["source"], "match": c["match"]} for c in cands[:3]]
        best_score = cands[0]["score"] if cands else 0.0
        if cands and best_score >= THRESHOLD:
            best = cands[0]
            alts = [(c.get("frase") or c["text"], c["score"], c.get("match", ""))
                    for c in cands[:10] if c["source"] == "conhecimento"]
            return {"text": best["text"], "source": best["source"], "confidence": round(min(1.0, best_score), 3),
                    "refs": best["refs"], "lang": lang, "top": top, "frase": best.get("frase"), "alts": alts}
        recent = {m["text"] for m in history[-6:] if m.get("role") == "bot"}
        if n_terms <= SHORT_MSG or self.rng.random() < 0.35:
            # sem resposta boa: diz que não entendeu / não sabe (respostas do próprio corpus)
            name = "nao_entendi" if n_terms <= SHORT_MSG else "nao_sei"
            options = self.special.get(lang, {}).get(name) or self.special.get("pt", {}).get(name) or []
            fresh = [o for o in options if o not in recent] or options
            if fresh:
                return {"text": self.rng.choice(fresh), "source": "conversa", "confidence": 0.0,
                        "refs": [], "lang": lang, "top": top}
        gen = self.creative(text, lang)
        gen.update(top=top, confidence=round(min(1.0, best_score), 3))
        return gen

    def creative(self, topic="", lang=None, unsure=True):
        """Gera uma frase nova com o modelo de trigramas, semeada pela palavra mais rara do tema."""
        lang = lang or (self.lid.predict(topic)[0] if topic else "pt")
        seeds = [w for w in surface_tokens(topic) if w in self.ng.bi and w.isalpha()]
        seed = max(seeds, key=lambda w: self.idf.get(stem(normalize(w)), 0.0)) if seeds else None
        sentence = self.ng.generate(seed=seed, rng=self.rng)
        prefix = self.rng.choice(UNSURE.get(lang, UNSURE["pt"])) if topic and unsure else ""
        return {"text": (prefix + " " + sentence).strip(), "source": "criativo", "confidence": 0.0,
                "refs": [], "lang": lang, "top": [], "seed": seed}

    # ------------------------------------------------------- aprendizado ---
    def observe_user(self, text, chat_id=None):
        """Aprende com a mensagem do usuário: memória + n-gramas (na hora, sem retreinar).
        Só grava afirmação sobre o usuário; se o decisor acha que é pergunta/ferramenta, não grava."""
        if not self.memory:
            return False
        if self.decisor is not None:
            d = self.decisor.decide(text, "intencao")
            if d["decisao"] not in ("conversa", "memoria") and d["confianca"] >= 0.6:
                return False
        if self.memory.remember(text, chat_id):
            if self.ready and self._ng is not None:      # não carrega o n-grama só por isso
                self._ng.learn(text)
            return True
        return False

    def teach(self, prompt, answer):
        """Ensina um par pergunta→resposta. Vale na hora e fica salvo no corpus."""
        lang = self.lid.predict(prompt + " " + answer)[0] if self.ready else "pt"
        if self.ready:
            block = {"prompts": [prompt], "answers": [answer], "lang": lang, "source": f"{lang}/aprendido.dlg"}
            self.dialogues.append(block)
            self.prompts.append({"q": prompt, "g": len(self.dialogues) - 1})
            self.didx.add(terms(prompt))
            self.ng.learn(answer)
        if self.corpus_dir:
            path = self.corpus_dir / lang / "aprendido.dlg"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"\n> {prompt}\n< {answer}\n")
        return lang

    def suggestions(self, k=3, avoid=()):
        """Perguntas de exemplo a partir dos títulos dos documentos que ele conhece."""
        if not self.ready or not self.docs:
            return []
        titles = list({d["title"] for d in self.docs if d["lang"] == "pt" and ":" not in d["title"]
                       and len(d["title"]) < 40 and d["title"] not in avoid})
        picks = self.rng.sample(titles, min(k, len(titles)))
        return [f"Me fala sobre {t}" for t in picks]

    def similar(self, word, k=8):
        return self.emb.most_similar(stem(normalize(word.strip())), k) if self.ready else []
