"""Modelo de linguagem de trigramas (cadeia de Markov de ordem 2) com backoff.

Aprende contagens de sequências de palavras e gera texto novo amostrando a
próxima palavra a partir das duas anteriores; se o trigrama não existe,
recua para o bigrama, depois para o unigrama ("stupid backoff").

Memória: depois do treino as tabelas são "congeladas" — cada contexto vira
(tupla de palavras, array de contagens) em vez de um Counter (≈4x menos RAM).
Se o modelo aprender algo novo depois (memória do chat, /ensinar), só aquele
contexto volta a ser um Counter.
"""
import array
import math
import random
from collections import Counter

from .text import detokenize, split_sentences, surface_tokens

BOS = "<s>"
EOS = "</s>"


def _items(v):
    return zip(*v) if isinstance(v, tuple) else v.items()


def _total(v):
    return sum(v[1]) if isinstance(v, tuple) else sum(v.values())


def _count(v, w):
    if isinstance(v, tuple):
        try:
            return v[1][v[0].index(w)]
        except ValueError:
            return 0
    return v[w]


def _freeze(v):
    if isinstance(v, tuple):
        return v
    return (tuple(v.keys()), array.array("I", v.values()))


def _bump(table, key, w):
    v = table.get(key)
    if v is None:
        table[key] = Counter({w: 1})
    else:
        if isinstance(v, tuple):
            v = table[key] = Counter(dict(zip(*v)))
        v[w] += 1


class NGram:
    def __init__(self):
        self.uni = Counter()
        self.bi = {}
        self.tri = {}

    def learn(self, text):
        for sent in split_sentences(text):
            toks = surface_tokens(sent)
            if len(toks) < 2:
                continue
            seq = [BOS, BOS] + toks + [EOS]
            for i in range(2, len(seq)):
                w = seq[i]
                self.uni[w] += 1
                _bump(self.bi, seq[i - 1], w)
                _bump(self.tri, seq[i - 2] + " " + seq[i - 1], w)

    def freeze(self):
        """Compacta todas as tabelas (chame depois de treinar)."""
        self.bi = {k: _freeze(v) for k, v in self.bi.items()}
        self.tri = {k: _freeze(v) for k, v in self.tri.items()}

    def _dist(self, w1, w2):
        d = self.tri.get(w1 + " " + w2)
        if d:
            return d
        d = self.bi.get(w2)
        if d:
            return d
        return self.uni

    def prob(self, w1, w2, w):
        """Probabilidade interpolada P(w | w1 w2)."""
        tri = self.tri.get(w1 + " " + w2)
        bi = self.bi.get(w2)
        p_tri = _count(tri, w) / _total(tri) if tri else 0.0
        p_bi = _count(bi, w) / _total(bi) if bi else 0.0
        p_uni = (self.uni[w] + 1) / (sum(self.uni.values()) + len(self.uni) + 1)
        return 0.6 * p_tri + 0.3 * p_bi + 0.1 * p_uni

    def score(self, text):
        """Log-probabilidade média por token (maior = mais "natural" pro modelo)."""
        toks = surface_tokens(text)
        if not toks:
            return float("-inf")
        seq = [BOS, BOS] + toks + [EOS]
        lp = sum(math.log(self.prob(seq[i - 2], seq[i - 1], seq[i])) for i in range(2, len(seq)))
        return lp / (len(seq) - 2)

    def generate(self, seed=None, max_words=35, temperature=0.8, rng=None):
        rng = rng or random
        out = []
        w1, w2 = BOS, BOS
        if seed and seed in self.bi:
            out.append(seed)
            w1, w2 = BOS, seed
        for _ in range(max_words):
            items = [(w, c) for w, c in _items(self._dist(w1, w2)) if w != BOS]
            if not items:
                break
            words, counts = zip(*items)
            weights = [c ** (1.0 / temperature) for c in counts]
            w = rng.choices(words, weights=weights)[0]
            if w == EOS:
                break
            out.append(w)
            w1, w2 = w2, w
        if out and out[-1] not in (".", "!", "?"):
            out.append(".")
        return detokenize(out)

    def prune(self, min_total=2):
        """Corpus grande: tira contextos de trigrama vistos 1 vez só (o backoff pro bigrama
        cobre). Corta o modelo pela metade ou mais sem mudar muito o texto gerado."""
        self.tri = {k: v for k, v in self.tri.items() if _total(v) >= min_total}

    def to_dict(self):
        return {"uni": dict(self.uni),
                "bi": {k: dict(_items(v)) for k, v in self.bi.items()},
                "tri": {k: dict(_items(v)) for k, v in self.tri.items()}}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.uni = Counter(d["uni"])
        m.bi = {k: (tuple(v), array.array("I", v.values())) for k, v in d["bi"].items()}
        m.tri = {k: (tuple(v), array.array("I", v.values())) for k, v in d["tri"].items()}
        return m


# ======================================================================================
# Dieta de RAM: n-gramas em SQLite (biblioteca padrão).
#
# Treino (NGramBuilder): cada palavra vira um id inteiro; trigramas/bigramas são contados como
# UM inteiro empacotado (id1<<42 | id2<<21 | id3) num Counter. Quando o Counter passa de
# FLUSH_AT entradas, despeja as contagens num SQLite temporário em disco e esvazia. A RAM do
# treino fica limitada, não importa o tamanho do corpus.
#
# Uso (NGramDB): o arquivo .db é consultado sob demanda — só os contextos que a geração
# precisa saem do disco. Nada de carregar 15 MB de JSON (≈200 MB de dicionários) na RAM.
# A conexão abre e fecha a cada consulta: o arquivo nunca fica preso (o Windows deixa retreinar).
# ======================================================================================
import os
import sqlite3
import tempfile

_BITS = 21
_MASK = (1 << _BITS) - 1
FLUSH_AT = 1_000_000


class NGramBuilder:
    def __init__(self, min_tri=2, min_bi=1, flush_at=FLUSH_AT):
        self.min_tri, self.min_bi, self.flush_at = min_tri, min_bi, flush_at
        self.ids = {BOS: 1, EOS: 2, "<unk>": 3}
        self.uni = array.array("I", [0, 0, 0, 0])
        self.tri = Counter()
        self.bi = Counter()
        self._tmpdir = tempfile.mkdtemp(prefix="consalex_ng_")
        self._db = sqlite3.connect(os.path.join(self._tmpdir, "counts.db"))
        self._db.execute("PRAGMA journal_mode=OFF")
        self._db.execute("PRAGMA synchronous=OFF")
        self._db.execute("PRAGMA cache_size=-32000")       # 32 MB de cache, no máximo
        self._db.execute("CREATE TABLE tri(k INTEGER PRIMARY KEY, c INTEGER)")
        self._db.execute("CREATE TABLE bi(k INTEGER PRIMARY KEY, c INTEGER)")
        self.flushes = 0

    def _id(self, w):
        i = self.ids.get(w)
        if i is None:
            if len(self.ids) >= _MASK:
                return 3
            i = self.ids[w] = len(self.ids) + 1
            self.uni.append(0)
        return i

    def learn(self, text):
        tri, bi, uni, _id = self.tri, self.bi, self.uni, self._id
        for sent in split_sentences(text):
            toks = surface_tokens(sent)
            if len(toks) < 2:
                continue
            a, b = 1, 1
            for w in toks + [EOS]:
                c = _id(w) if w != EOS else 2
                uni[c] += 1
                bi[(b << _BITS) | c] += 1
                tri[(a << (2 * _BITS)) | (b << _BITS) | c] += 1
                a, b = b, c
        if len(tri) > self.flush_at or len(bi) > self.flush_at:
            self.flush()

    def flush(self):
        for name, table in (("tri", self.tri), ("bi", self.bi)):
            if table:
                self._db.executemany(f"INSERT INTO {name}(k,c) VALUES(?,?) "
                                     f"ON CONFLICT(k) DO UPDATE SET c=c+excluded.c", table.items())
                table.clear()
        self._db.commit()
        self.flushes += 1

    def save(self, path):
        """Escreve o modelo final (.db) e devolve estatísticas."""
        self.flush()
        path = str(path)
        tmp = path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        out = sqlite3.connect(tmp)
        out.execute("PRAGMA journal_mode=OFF")
        out.execute("PRAGMA synchronous=OFF")
        out.execute("CREATE TABLE vocab(id INTEGER PRIMARY KEY, w TEXT UNIQUE, c INTEGER)")
        out.execute("CREATE TABLE bi(ctx INTEGER PRIMARY KEY, ws BLOB, cs BLOB)")
        out.execute("CREATE TABLE tri(ctx INTEGER PRIMARY KEY, ws BLOB, cs BLOB)")
        out.execute("CREATE TABLE info(k TEXT PRIMARY KEY, v)")
        uni = self.uni
        out.executemany("INSERT INTO vocab VALUES(?,?,?)", ((i, w, uni[i]) for w, i in self.ids.items()))
        stats = {}
        for name, shift, min_c in (("bi", _BITS, self.min_bi), ("tri", _BITS, self.min_tri)):
            rows = self._db.execute(f"SELECT k, c FROM {name} WHERE c >= ? ORDER BY k", (min_c,))
            n_ctx = 0

            def grouped():
                nonlocal n_ctx
                cur, ws, cs = None, array.array("I"), array.array("I")
                for k, c in rows:
                    ctx = k >> shift
                    if ctx != cur:
                        if cur is not None:
                            n_ctx += 1
                            yield cur, ws.tobytes(), cs.tobytes()
                        cur, ws, cs = ctx, array.array("I"), array.array("I")
                    ws.append(k & _MASK)
                    cs.append(min(c, 0xFFFFFFFF))
                if cur is not None:
                    n_ctx += 1
                    yield cur, ws.tobytes(), cs.tobytes()
            out.executemany(f"INSERT INTO {name} VALUES(?,?,?)", grouped())
            stats[name] = n_ctx
        total = sum(uni)
        out.executemany("INSERT INTO info VALUES(?,?)", [("total", total), ("vocab", sum(1 for c in uni if c))])
        out.commit()
        out.close()
        os.replace(tmp, path)
        self.close()
        stats["vocab"] = len(self.ids)
        return stats

    def close(self):
        try:
            self._db.close()
        except Exception:
            pass
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)


class _BiView:
    """`palavra in ng.bi` (usado pra escolher a semente da geração) sem carregar a tabela."""

    def __init__(self, owner):
        self.owner = owner

    def __contains__(self, w):
        o = self.owner
        return w in o.mem.bi or o._ctx_rows("bi", [w]) is not None


class NGramDB:
    """Mesma interface do NGram (generate/score/prob/learn/bi), lendo do SQLite sob demanda.
    O que for aprendido depois (memória do chat, /ensinar) fica num NGram pequeno em RAM."""

    TOP_UNI = 3000

    def __init__(self, path):
        self.path = str(path)
        # URI só-leitura (file:///C:/Users/Fulano%20de%20Tal/... no Windows: espaço e acento escapados)
        from pathlib import Path as _P
        self._uri = _P(path).resolve().as_uri() + "?mode=ro"
        self.mem = NGram()
        self.bi = _BiView(self)
        self._id_cache = {}
        self._word_cache = {}
        self._top = None
        with self._conn() as c:
            info = dict(c.execute("SELECT k, v FROM info"))
        self.total, self.vocab = info.get("total", 1) or 1, info.get("vocab", 1) or 1

    def _conn(self):
        class _C:                      # abre, usa e FECHA (contextlib.closing + leitura apenas)
            def __init__(s):
                s.c = sqlite3.connect(self._uri, uri=True)

            def __enter__(s):
                return s.c

            def __exit__(s, *a):
                s.c.close()
        return _C()

    def _ids(self, c, words):
        out = []
        for w in words:
            i = self._id_cache.get(w)
            if i is None:
                r = c.execute("SELECT id FROM vocab WHERE w=?", (w,)).fetchone()
                i = r[0] if r else 0
                if len(self._id_cache) > 20000:
                    self._id_cache.clear()
                self._id_cache[w] = i
            out.append(i)
        return out

    def _words(self, c, ids):
        missing = [i for i in set(ids) if i not in self._word_cache]
        for k in range(0, len(missing), 500):
            chunk = missing[k:k + 500]
            q = "SELECT id, w FROM vocab WHERE id IN (%s)" % ",".join("?" * len(chunk))
            for i, w in c.execute(q, chunk):
                self._word_cache[i] = w
        if len(self._word_cache) > 50000:
            keep = {i: self._word_cache[i] for i in ids if i in self._word_cache}
            self._word_cache = keep
        return [self._word_cache.get(i, "") for i in ids]

    def _ctx_rows(self, table, words, c=None):
        """→ [(palavra, contagem)] do contexto, ou None."""
        own = c is None
        if own:
            cm = self._conn()
            c = cm.__enter__()
        try:
            ids = self._ids(c, words)
            if not all(ids):
                return None
            key = ids[0] if table == "bi" else (ids[0] << _BITS) | ids[1]
            r = c.execute(f"SELECT ws, cs FROM {table} WHERE ctx=?", (key,)).fetchone()
            if not r:
                return None
            ws, cs = array.array("I"), array.array("I")
            ws.frombytes(r[0])
            cs.frombytes(r[1])
            return list(zip(self._words(c, list(ws)), cs))
        finally:
            if own:
                cm.__exit__(None, None, None)

    def _uni_top(self, c):
        if self._top is None:
            self._top = list(c.execute("SELECT w, c FROM vocab ORDER BY c DESC LIMIT ?", (self.TOP_UNI,)))
        return self._top

    def _merge(self, db_rows, mem_v):
        if not mem_v:
            return db_rows
        d = dict(db_rows or [])
        for w, n in _items(mem_v):
            d[w] = d.get(w, 0) + n
        return list(d.items())

    def _dist(self, w1, w2, c):
        d = self._merge(self._ctx_rows("tri", [w1, w2], c), self.mem.tri.get(w1 + " " + w2))
        if d:
            return d
        d = self._merge(self._ctx_rows("bi", [w2], c), self.mem.bi.get(w2))
        if d:
            return d
        return self._merge(self._uni_top(c), self.mem.uni)

    def learn(self, text):
        self.mem.learn(text)

    def prob(self, w1, w2, w, c=None):
        own = c is None
        if own:
            cm = self._conn()
            c = cm.__enter__()
        try:
            tri = self._merge(self._ctx_rows("tri", [w1, w2], c), self.mem.tri.get(w1 + " " + w2))
            bi = self._merge(self._ctx_rows("bi", [w2], c), self.mem.bi.get(w2))
            p_tri = (dict(tri).get(w, 0) / sum(n for _, n in tri)) if tri else 0.0
            p_bi = (dict(bi).get(w, 0) / sum(n for _, n in bi)) if bi else 0.0
            r = c.execute("SELECT c FROM vocab WHERE w=?", (w,)).fetchone()
            cu = (r[0] if r else 0) + self.mem.uni[w]
            p_uni = (cu + 1) / (self.total + self.vocab + 1)
            return 0.6 * p_tri + 0.3 * p_bi + 0.1 * p_uni
        finally:
            if own:
                cm.__exit__(None, None, None)

    def score(self, text):
        toks = surface_tokens(text)
        if not toks:
            return float("-inf")
        seq = [BOS, BOS] + toks + [EOS]
        with self._conn() as c:
            lp = sum(math.log(self.prob(seq[i - 2], seq[i - 1], seq[i], c)) for i in range(2, len(seq)))
        return lp / (len(seq) - 2)

    def generate(self, seed=None, max_words=35, temperature=0.8, rng=None):
        rng = rng or random
        out = []
        w1, w2 = BOS, BOS
        with self._conn() as c:
            if seed and seed in self.bi:
                out.append(seed)
                w1, w2 = BOS, seed
            for _ in range(max_words):
                items = [(w, n) for w, n in self._dist(w1, w2, c) if w != BOS and w]
                if not items:
                    break
                words, counts = zip(*items)
                weights = [n ** (1.0 / temperature) for n in counts]
                w = rng.choices(words, weights=weights)[0]
                if w == EOS:
                    break
                out.append(w)
                w1, w2 = w2, w
        if out and out[-1] not in (".", "!", "?"):
            out.append(".")
        return detokenize(out)

    def freeze(self):
        self.mem.freeze()


def _open_db(cls, path):
    return NGramDB(path)


NGram.open_db = classmethod(_open_db)
