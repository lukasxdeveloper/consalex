"""Correção ortográfica pelo vocabulário do próprio modelo (estilo SymSpell).

SymSpell clássico pré-calcula TODAS as deleções até distância 2 de cada palavra — rápido,
mas em Python passaria de 300 MB. Aqui: índice só com deleções de distância 1, e a
consulta também gera as suas deleções de distância 1. Duas palavras se encontram se
ficam iguais apagando no máximo uma letra de cada lado, o que cobre os erros comuns:
  letra faltando   "nort"     → "norte"        (a palavra certa, sem 1 letra, = digitada)
  letra sobrando   "pythonn"  → "python"
  letra trocada    "einstain" → "einstein"     (apagando a letra trocada dos dois lados)
  letras invertidas "pyhton"  → "python"
Depois confirma com distância de Damerau-Levenshtein ≤ 2 e escolhe pela frequência.

Só corrige palavra que NÃO está no vocabulário, com 4+ letras, e só troca por palavra
frequente — pra não "corrigir" nome próprio que ele simplesmente não conhece.
"""
import re

from .text import normalize

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*")


def damerau(a, b, limit=3):
    """Distância de Damerau-Levenshtein (transposição conta 1), com corte em `limit`."""
    if abs(len(a) - len(b)) >= limit:
        return limit
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        best = cur[0]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
            best = min(best, cur[j])
        if best >= limit:
            return limit
        prev2, prev = prev, cur
    return prev[-1]


def _deletes1(w):
    return {w[:i] + w[i + 1:] for i in range(len(w))}


class Speller:
    MIN_LEN = 4
    MIN_FREQ = 3

    def __init__(self, vocab):
        """vocab: {forma_normalizada: [forma_escrita_mais_comum, frequência]}"""
        self.vocab = vocab
        self._index = None

    def _build(self):
        idx = {}
        for w, (_, f) in self.vocab.items():
            if f < self.MIN_FREQ or len(w) < self.MIN_LEN - 1:
                continue
            for d in _deletes1(w) | {w}:
                idx.setdefault(d, []).append(w)
        self._index = idx

    def suggest(self, word):
        """Melhor correção pra uma palavra (normalizada) ou None."""
        w = normalize(word)
        if len(w) < self.MIN_LEN or w in self.vocab:
            return None
        if self._index is None:
            self._build()
        cands = set()
        for d in _deletes1(w) | {w}:
            cands.update(self._index.get(d, ()))
        best = None
        for c in cands:
            dist = damerau(w, c)
            if dist > 2 or (dist == 2 and len(w) < 6):
                continue
            key = (dist, -self.vocab[c][1])
            if best is None or key < best[0]:
                best = (key, c)
        return best[1] if best else None

    def correct(self, text):
        """Corrige o texto. Retorna (texto_corrigido, [(errado, certo), ...])."""
        changes = []

        def fix(m):
            word = m.group(0)
            c = self.suggest(word)
            if not c:
                return word
            surface = self.vocab[c][0]
            if word[:1].isupper():
                surface = surface[:1].upper() + surface[1:]
            changes.append((word, surface))
            return surface

        fixed = _TOKEN_RE.sub(fix, text)
        return fixed, changes


def build_vocab(texts, min_freq=2, max_words=120_000):
    """Conta as palavras (forma escrita, com acento) e guarda a forma mais comum de cada uma."""
    from collections import Counter
    forms = Counter()
    for t in texts:
        forms.update(w.lower() for w in _TOKEN_RE.findall(t))
    total, best = Counter(), {}
    for surface, f in forms.items():
        n = normalize(surface)
        total[n] += f
        if n not in best or f > forms[best[n]]:
            best[n] = surface            # "física" ganha de "fisica" se aparece mais
    items = [(n, [best[n], f]) for n, f in total.most_common(max_words) if f >= min_freq]
    return dict(items)
