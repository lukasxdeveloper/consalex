"""Estruturas compactas pra textos grandes (dieta de RAM), só com a biblioteca padrão.

TextColumn: N textos num único bloco UTF-8 + array de offsets. col[i] decodifica só o texto i.
TermStore:  N listas de termos como UM array de ids inteiros + offsets (4 bytes por palavra,
            em vez de 8 do ponteiro + ~60 de uma lista Python por frase).
"""
import array


class TextColumn:
    def __init__(self, blob=None, offs=None):
        self._blob = blob if blob is not None else array.array("B")
        self._offs = offs if offs is not None else array.array("I", [0])
        self._view = None

    def append(self, text):
        self._view = None
        self._blob.frombytes(text.encode("utf-8"))
        self._offs.append(len(self._blob))

    def __len__(self):
        return len(self._offs) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if self._view is None:
            self._view = memoryview(self._blob)
        return self._view[self._offs[i]:self._offs[i + 1]].tobytes().decode("utf-8")

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def release(self):
        """Solta o memoryview (precisa antes de crescer o bloco de novo)."""
        if self._view is not None:
            self._view.release()
            self._view = None

    @property
    def arrays(self):
        return self._blob, self._offs


class TermStore:
    def __init__(self):
        self.ids = {}
        self.terms = []
        self.flat = array.array("I")
        self.offs = array.array("I", [0])

    def append(self, terms):
        ids, flat = self.ids, self.flat
        for t in terms:
            i = ids.get(t)
            if i is None:
                i = ids[t] = len(self.terms)
                self.terms.append(t)
            flat.append(i)
        self.offs.append(len(flat))

    def __len__(self):
        return len(self.offs) - 1

    def n_tokens(self):
        return len(self.flat)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return _TermView(self, range(*i.indices(len(self))))
        tl, flat = self.terms, self.flat
        return [tl[j] for j in flat[self.offs[i]:self.offs[i + 1]]]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class _TermView:
    """Fatia de um TermStore (ex.: amostra 1 a cada N frases) sem copiar nada."""

    def __init__(self, store, rng):
        self.store, self.rng = store, rng

    def __len__(self):
        return len(self.rng)

    def __iter__(self):
        return (self.store[i] for i in self.rng)
