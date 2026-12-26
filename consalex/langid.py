"""Detecção de idioma com Naive Bayes multinomial sobre palavras + trigramas de caracteres.

Treinado com o próprio corpus (a pasta corpus/<idioma>/ dá o rótulo).
"""
import math
from collections import Counter

from .text import normalize, _WORD_RE


def features(text):
    for w in _WORD_RE.findall(normalize(text)):
        yield "w:" + w
        padded = f" {w} "
        for i in range(len(padded) - 2):
            yield padded[i:i + 3]


class LangID:
    def __init__(self):
        self.counts = {}   # idioma -> Counter(feature)
        self.docs = Counter()

    def learn(self, text, lang):
        self.counts.setdefault(lang, Counter()).update(features(text))
        self.docs[lang] += 1
        self._cache = None

    def _stats(self):
        if getattr(self, "_cache", None) is None:
            vocab = len(set().union(*self.counts.values())) + 1
            totals = {lang: sum(c.values()) for lang, c in self.counts.items()}
            self._cache = (vocab, totals)
        return self._cache

    def predict(self, text):
        """Retorna (idioma, probabilidade)."""
        if not self.counts:
            return "pt", 0.0
        feats = Counter(features(text))
        vocab, totals = self._stats()
        total_docs = sum(self.docs.values())
        logp = {}
        for lang, cnt in self.counts.items():
            total = totals[lang]
            lp = math.log(self.docs[lang] / total_docs)
            for f, n in feats.items():
                lp += n * math.log((cnt[f] + 1) / (total + vocab))
            logp[lang] = lp
        m = max(logp.values())
        z = sum(math.exp(v - m) for v in logp.values())
        best = max(logp, key=logp.get)
        return best, math.exp(logp[best] - m) / z

    def to_dict(self):
        return {"counts": {k: dict(v) for k, v in self.counts.items()}, "docs": dict(self.docs)}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.counts = {k: Counter(v) for k, v in d["counts"].items()}
        m.docs = Counter(d["docs"])
        return m
