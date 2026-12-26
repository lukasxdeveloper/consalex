"""Índice invertido com ranking BM25 (Okapi), incremental e compacto.

score(d, q) = Σ_t  w_q(t) · idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))

Memória: cada lista de postings é guardada como dois `array` de inteiros (doc: 4 bytes,
tf: 2 bytes), não como milhões de tuplas Python (~60+ bytes cada). Com 15 MB de texto
isso é a diferença entre ~800 MB e ~30 MB. No disco, os arrays vão em base64.
"""
import array
import base64
import heapq
import math
from collections import Counter, defaultdict


def _new():
    return (array.array("I"), array.array("H"))


def _enc(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def _dec(typecode, s):
    a = array.array(typecode)
    a.frombytes(base64.b64decode(s))
    return a


class BM25:
    def __init__(self, k1=1.4, b=0.75):
        self.k1 = k1
        self.b = b
        self.postings = defaultdict(_new)   # termo -> (array docs, array tfs)
        self.lengths = array.array("I")
        self.total_len = 0

    def __len__(self):
        return len(self.lengths)

    def add(self, terms):
        doc = len(self.lengths)
        for t, tf in Counter(terms).items():
            docs, tfs = self.postings[t]
            docs.append(doc)
            tfs.append(min(tf, 65535))
        self.lengths.append(len(terms))
        self.total_len += len(terms)
        return doc

    def docs_of(self, term):
        """Documentos onde o termo aparece (array; vazio se não aparece)."""
        p = self.postings.get(term)
        return p[0] if p else ()

    def df(self, term):
        p = self.postings.get(term)
        return len(p[0]) if p else 0

    def idf(self, term):
        n = len(self.lengths)
        df = self.df(term)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query, k=20):
        """query: lista de termos ou dict {termo: peso}. Retorna [(doc, score)]."""
        if not self.lengths:
            return []
        weights = query if isinstance(query, dict) else Counter(query)
        avg = self.total_len / len(self.lengths) or 1.0
        k1, b, lengths = self.k1, self.b, self.lengths
        scores = defaultdict(float)
        for t, w in weights.items():
            p = self.postings.get(t)
            if not p:
                continue
            wi = w * self.idf(t)
            for doc, tf in zip(*p):
                scores[doc] += wi * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[doc] / avg))
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])

    def to_dict(self):
        return {"k1": self.k1, "b": self.b, "format": 2, "lengths": _enc(self.lengths),
                "postings": {t: [_enc(array.array("I", d)), _enc(array.array("H", f))]
                             for t, (d, f) in self.postings.items()}}

    # ---- formato binário compacto (model/*.bin): todas as listas de postings num array só
    def to_arrays(self, prefix):
        terms = list(self.postings.keys())
        offs, docs, tfs = array.array("I", [0]), array.array("I"), array.array("H")
        for t in terms:
            d, f = self.postings[t]
            docs.extend(d)
            tfs.extend(f)
            offs.append(len(docs))
        blob = array.array("B", "\n".join(terms).encode("utf-8"))
        meta = {"k1": self.k1, "b": self.b}
        return meta, {prefix + "terms": blob, prefix + "offs": offs, prefix + "docs": docs,
                      prefix + "tfs": tfs, prefix + "lengths": self.lengths}

    @classmethod
    def from_arrays(cls, meta, arrays, prefix):
        idx = cls(meta["k1"], meta["b"])
        blob = arrays[prefix + "terms"]
        terms = blob.tobytes().decode("utf-8").split("\n") if len(blob) else []
        idx.postings = _PackedPostings(terms, arrays[prefix + "offs"], arrays[prefix + "docs"],
                                       arrays[prefix + "tfs"])
        idx.lengths = arrays[prefix + "lengths"]
        idx.total_len = sum(idx.lengths)
        return idx

    @classmethod
    def from_dict(cls, d):
        idx = cls(d["k1"], d["b"])
        if d.get("format") == 2:
            idx.lengths = _dec("I", d["lengths"])
            for t, (docs, tfs) in d["postings"].items():
                idx.postings[t] = (_dec("I", docs), _dec("H", tfs))
        else:                                   # modelo antigo: listas [[doc, tf], ...]
            idx.lengths = array.array("I", d["lengths"])
            for t, pl in d["postings"].items():
                idx.postings[t] = (array.array("I", (p[0] for p in pl)), array.array("H", (p[1] for p in pl)))
        idx.total_len = sum(idx.lengths)
        return idx


class _PackedPostings:
    """Postings "congelados": 1 array de docs + 1 de tfs pro índice inteiro, e cada termo aponta
    pra uma fatia (memoryview, sem cópia). Em vez de 2 arrays Python por termo (×100 mil termos),
    são 3 arrays no total. Termo novo (/ensinar) ou alterado vai pra um overlay normal."""

    def __init__(self, terms, offs, docs, tfs):
        self._index = {t: i for i, t in enumerate(terms)}
        self._offs, self._docs, self._tfs = offs, memoryview(docs), memoryview(tfs)
        self._extra = {}

    def _packed(self, t):
        i = self._index.get(t)
        if i is None:
            return None
        a, b = self._offs[i], self._offs[i + 1]
        return (self._docs[a:b], self._tfs[a:b])

    def get(self, t, default=None):
        v = self._extra.get(t)
        if v is not None:
            return v
        v = self._packed(t)
        return default if v is None else v

    def __getitem__(self, t):                 # usado por add(): vira array editável
        v = self._extra.get(t)
        if v is None:
            p = self._packed(t)
            v = (array.array("I", p[0]), array.array("H", p[1])) if p else _new()
            self._extra[t] = v
        return v

    def __contains__(self, t):
        return t in self._extra or t in self._index

    def __len__(self):
        return len(self._index) + sum(1 for t in self._extra if t not in self._index)

    def keys(self):
        yield from self._index
        yield from (t for t in self._extra if t not in self._index)

    __iter__ = keys

    def items(self):
        for t in self.keys():
            yield t, self.get(t)
