"""Vetores: TF-IDF esparso e word embeddings treinados do zero.

Embeddings = PPMI + random indexing:
  1. Conta co-ocorrências numa janela (peso 1/distância).
  2. Converte em PPMI (Positive Pointwise Mutual Information), com a
     suavização de contexto ^0.75 (a mesma ideia do word2vec).
  3. Projeta cada linha PPMI (dimensão = vocabulário) para `dim` dimensões
     usando vetores-índice aleatórios esparsos (±1). Isso aproxima o
     PPMI+SVD clássico sem precisar de álgebra linear pesada / numpy.
Palavras que aparecem em contextos parecidos ficam com vetores parecidos.
"""
import array
import base64
import math
import random
import zlib
from collections import Counter, defaultdict


# ---------------------------------------------------------------- TF-IDF ---

def normalize_sparse(vec):
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {t: v / norm for t, v in vec.items()} if norm else {}


def tfidf_vector(terms, idf, default_idf=1.0):
    if isinstance(terms, dict):
        tf = terms
    else:
        tf = Counter(terms)
    # tf sublinear; pesos fracionários (< 1) vêm do contexto da conversa e entram lineares
    vec = {t: (1 + math.log(c) if c >= 1 else c) * idf.get(t, default_idf)
           for t, c in tf.items() if c > 0}
    return normalize_sparse(vec)


def cosine_sparse(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[t] for t, v in a.items() if t in b)


# ------------------------------------------------------------ dense utils ---

def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else None


def _index_vector(term, dim, nnz, seed):
    rng = random.Random(zlib.crc32(term.encode("utf-8")) ^ seed)
    return [(p, 1.0 if rng.random() < 0.5 else -1.0) for p in rng.sample(range(dim), nnz)]


# ------------------------------------------------------------- embeddings ---

class Embeddings:
    def __init__(self, dim=128, vectors=None):
        self.dim = dim
        self.vectors = vectors or {}

    def __len__(self):
        return len(self.vectors)

    def __contains__(self, term):
        return term in self.vectors

    @classmethod
    def train(cls, sentences, dim=128, window=4, min_count=2, nnz=8, seed=1337, max_vocab=None,
              max_context=10000):
        """sentences: lista de listas de termos.
        max_vocab: vetores só pras N palavras mais frequentes.
        max_context: só as N palavras mais frequentes contam como *contexto* — contexto raro
        tem PMI enorme e quase aleatório, e é a maior fonte de ruído do PPMI."""
        freq = Counter(t for s in sentences for t in s)
        ranked = [t for t, c in freq.most_common() if c >= min_count]
        vocab = set(ranked[:max_vocab] if max_vocab else ranked)
        contexts = set(ranked[:max_context])
        n_tokens = sum(freq.values())
        min_pair = 2.0 if n_tokens > 200_000 else 0.0   # em corpus grande, ignora co-ocorrência isolada
        cooc = defaultdict(Counter)
        for s in sentences:
            toks = [t for t in s if t in vocab]
            for i, w in enumerate(toks):
                for j in range(max(0, i - window), i):
                    c = toks[j]
                    if c != w:
                        wt = 1.0 / (i - j)
                        if c in contexts:
                            cooc[w][c] += wt
                        if w in contexts:
                            cooc[c][w] += wt
        row = {w: sum(ctx.values()) for w, ctx in cooc.items()}
        col = Counter()
        for ctx in cooc.values():
            col.update(ctx)
        total = sum(row.values()) or 1.0
        smooth = {c: n ** 0.75 for c, n in col.items()}
        z = sum(smooth.values()) or 1.0
        index_cache = {}
        vectors = {}
        for w, ctx in cooc.items():
            v = [0.0] * dim
            pw = row[w] / total
            for c, n in ctx.items():
                if n < min_pair:
                    continue
                pmi = math.log((n / total) / (pw * smooth[c] / z))
                if pmi <= 0:
                    continue
                iv = index_cache.get(c)
                if iv is None:
                    iv = index_cache[c] = _index_vector(c, dim, nnz, seed)
                for pos, sign in iv:
                    v[pos] += sign * pmi
            u = _unit(v)
            if u:
                vectors[w] = array.array("f", u)
        return cls(dim, vectors)

    def sentence_vector(self, terms, idf=None):
        acc = [0.0] * self.dim
        hit = False
        for t in terms:
            v = self.vectors.get(t)
            if v is None:
                continue
            w = idf.get(t, 1.0) if idf else 1.0
            for i, x in enumerate(v):
                acc[i] += w * x
            hit = True
        return _unit(acc) if hit else None

    def similarity(self, a, b):
        va, vb = self.vectors.get(a), self.vectors.get(b)
        return cosine(va, vb) if va and vb else 0.0

    def most_similar(self, term, k=8):
        v = self.vectors.get(term)
        if v is None:
            return []
        scored = ((cosine(v, u), t) for t, u in self.vectors.items() if t != term)
        return sorted(scored, reverse=True)[:k]

    def to_dict(self):
        enc = {t: base64.b64encode(array.array("f", v).tobytes()).decode("ascii")
               for t, v in self.vectors.items()}
        return {"dim": self.dim, "vectors": enc}

    @classmethod
    def from_dict(cls, d):
        vecs = {}
        for t, s in d["vectors"].items():
            a = array.array("f")
            a.frombytes(base64.b64decode(s))
            vecs[t] = a
        return cls(d["dim"], vecs)
