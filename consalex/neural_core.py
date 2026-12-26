"""ConsAlex Neural Core — SQLite FTS5 + TF-IDF + Entity Graph + 3D Synaptic Core Engine."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STOPWORDS = {
    "a", "ao", "aos", "as", "ate", "com", "como", "da", "das", "de", "dela", "dele",
    "deles", "delas", "depois", "do", "dos", "e", "ela", "elas", "ele", "eles", "em",
    "entre", "era", "eram", "essa", "essas", "esse", "esses", "esta", "estas", "este",
    "estes", "estao", "estava", "eu", "foi", "foram", "ha", "isso", "isto", "ja", "la",
    "lhe", "mais", "mas", "me", "mesmo", "meu", "minha", "muito", "na", "nao", "nas",
    "nem", "no", "nos", "nossa", "nosso", "num", "numa", "o", "os", "ou", "para", "pela",
    "pelas", "pelo", "pelos", "por", "porque", "pode", "podem", "qual", "quais", "quando",
    "que", "quem", "se", "sem", "ser", "seu", "seus", "sua", "suas", "sao", "so", "sobre",
    "tambem", "te", "tem", "ter", "teu", "toda", "todas", "todo", "todos", "tu", "um",
    "uma", "umas", "uns", "vai", "vao", "voce", "voces", "fazer", "feito", "sendo",
    "ainda", "assim", "aqui", "onde", "entao", "durante", "apos", "antes", "contra",
    "atraves", "alem", "cada", "dois", "duas", "tres", "outro", "outra", "outros",
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "you", "your", "they", "their", "them", "she", "her",
    "his", "him", "its", "our", "out", "can", "will", "would", "could", "should", "been",
    "being", "into", "about", "than", "then", "there", "these", "those", "what", "which",
    "who", "whom", "when", "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "own", "same", "too", "very", "just",
    "also", "over", "under", "again", "once", "here", "does", "did", "doing", "because",
    "while", "between", "through", "during", "before", "after", "above", "below",
}

SOURCE_TYPES = ("texto", "markdown", "pasta", "imagem", "auto_treino", "corpus")


def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    toks = re.findall(r"[a-z0-9_+#]{2,}", norm)
    return [t for t in toks if t not in STOPWORDS and not t.isdigit() and len(t) <= 32]


def detect_lang(text: str) -> str:
    norm = " " + normalize_text(text[:2500]) + " "
    pt_hits = sum(norm.count(w) for w in (" que ", " nao ", " para ", " com ", " uma ", " dos ", " das ", " sao ", " tambem ", " sobre "))
    en_hits = sum(norm.count(w) for w in (" the ", " and ", " that ", " with ", " from ", " this ", " which ", " were ", " their ", " about "))
    if pt_hits >= en_hits and pt_hits > 0:
        return "pt"
    if en_hits > pt_hits:
        return "en"
    return "pt"


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ0-9\"'\(])", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def extract_keywords(text: str, title: str = "", top_k: int = 16) -> List[str]:
    counts = Counter(tokenize(text))
    for t in tokenize(title):
        counts[t] += 5
    return [w for w, _ in counts.most_common(top_k)]


def extract_entities_and_facts(title: str, text: str) -> Tuple[List[Dict[str, str]], List[str]]:
    entities: List[Dict[str, str]] = []
    seen_ent = set()
    facts: List[str] = []

    def add_ent(name: str, kind: str, definition: str = ""):
        clean = re.sub(r"\s+", " ", name).strip(" -:;,.()[]\"'")
        if len(clean) < 2 or len(clean) > 64:
            return
        nk = normalize_text(clean)
        if nk in STOPWORDS or nk in seen_ent:
            return
        seen_ent.add(nk)
        entities.append({"name": clean, "norm_name": nk, "kind": kind, "definition": definition[:320]})

    sents = split_sentences(text[:6000])
    lead_def = sents[0][:320] if sents else text[:240].strip()
    if title and len(title.strip()) >= 2:
        add_ent(title.strip(), "concept", lead_def)

    def_patterns = [
        re.compile(r"^([A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][^.,;:!?]{1,52}?)\s+(?:é|foi|são|foram|significa|consiste em|representa|refere-se a)\s+(.{18,260})", re.UNICODE),
        re.compile(r"^([A-Z][^.,;:!?]{1,52}?)\s+(?:is|was|are|were|refers to|means)\s+(?:a|an|the)?\s*(.{18,260})", re.UNICODE),
    ]
    for s in sents[:35]:
        if len(facts) >= 8:
            break
        for pat in def_patterns:
            m = pat.match(s)
            if m:
                subj = m.group(1).strip()
                if len(subj.split()) <= 6:
                    facts.append(s[:320])
                    add_ent(subj, "concept", s[:320])
                    break

    if not facts and sents:
        for s in sents[:3]:
            if 30 <= len(s) <= 320:
                facts.append(s)

    proper = re.findall(r"\b([A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][a-záàâãéêíóôõúç]{2,}(?:\s+(?:de|da|do|dos|das|of|the)?\s*[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][a-záàâãéêíóôõúç]{2,}){1,3})\b", text[:5000])
    for name, _ in Counter(proper).most_common(10):
        add_ent(name, "entity", "")

    return entities[:14], facts[:8]


def chunk_text(text: str, title: str = "", is_markdown: bool = False, max_chars: int = 900) -> List[Dict[str, str]]:
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []

    sections: List[Tuple[str, str]] = []
    if is_markdown:
        cur_heading = title or "Visão Geral"
        buf: List[str] = []
        for line in raw.split("\n"):
            hm = re.match(r"^(#{1,4})\s+(.+?)\s*#*$", line)
            if hm:
                if buf:
                    sections.append((cur_heading, "\n".join(buf).strip()))
                    buf = []
                cur_heading = hm.group(2).strip()
            else:
                buf.append(line)
        if buf:
            sections.append((cur_heading, "\n".join(buf).strip()))
    else:
        sections.append((title or "Conteúdo", raw))

    chunks: List[Dict[str, str]] = []
    for heading, body in sections:
        if not body:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
        cur = ""
        for p in paras:
            if len(p) > max_chars:
                if cur:
                    chunks.append({"heading": heading, "text": cur.strip()})
                    cur = ""
                sents = split_sentences(p) or [p[i:i + max_chars] for i in range(0, len(p), max_chars)]
                for s in sents:
                    if len(cur) + len(s) + 1 > max_chars and cur:
                        chunks.append({"heading": heading, "text": cur.strip()})
                        cur = s
                    else:
                        cur = (cur + " " + s).strip() if cur else s
            elif len(cur) + len(p) + 2 > max_chars and cur:
                chunks.append({"heading": heading, "text": cur.strip()})
                cur = p
            else:
                cur = (cur + "\n\n" + p).strip() if cur else p
        if cur.strip():
            chunks.append({"heading": heading, "text": cur.strip()})

    return chunks[:80]


def _try_safe_math(q: str) -> Optional[str]:
    import ast, operator
    m = re.search(r"(-?\d+(?:[.,]\d+)?(?:\s*[+\-*/^%]\s*-?\d+(?:[.,]\d+)?)+)", q)
    if not m:
        return None
    expr = m.group(1).replace(",", ".").replace("^", "**")
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError("unsupported")
    try:
        val = ev(ast.parse(expr, mode="eval").body)
        out = int(val) if isinstance(val, float) and val.is_integer() else round(val, 6)
        return f"Resultado de **{m.group(1).strip()}** = **{out}**"
    except Exception:
        return None


def _clean_display_sentence(s: str) -> str:
    s = re.sub(r"^//[^\n#]*", "", s or "").strip()
    s = re.sub(r"^#+\s*[^.!?\n]{1,80}\s+", "", s).strip()
    return s


class NeuralCore:
    """SQLite FTS5 + TF-IDF + Entity Graph + 3D Synaptic Core."""

    def __init__(self, db_path: str | Path, corpus_dir: Optional[str | Path] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.corpus_dir = Path(corpus_dir) if corpus_dir else None
        self._lock = threading.RLock()
        self._events: List[Dict[str, Any]] = []
        self._event_seq = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_path TEXT DEFAULT '',
                    lang TEXT DEFAULT 'pt',
                    tags TEXT DEFAULT '',
                    summary TEXT DEFAULT '',
                    keywords_json TEXT DEFAULT '[]',
                    entities_json TEXT DEFAULT '[]',
                    facts_json TEXT DEFAULT '[]',
                    metadata_json TEXT DEFAULT '{}',
                    thumb_path TEXT DEFAULT '',
                    chunk_count INTEGER DEFAULT 0,
                    char_count INTEGER DEFAULT 0,
                    trained_at REAL NOT NULL,
                    weight REAL DEFAULT 1.0,
                    content_hash TEXT UNIQUE
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    heading TEXT DEFAULT '',
                    text TEXT NOT NULL,
                    keywords_json TEXT DEFAULT '[]'
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    title, heading, text, tags,
                    tokenize='unicode61 remove_diacritics 2'
                );
                CREATE TABLE IF NOT EXISTS entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    norm_name TEXT NOT NULL,
                    kind TEXT DEFAULT 'concept',
                    definition TEXT DEFAULT '',
                    node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    mentions INTEGER DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities(norm_name);
                CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(source_type);
                CREATE INDEX IF NOT EXISTS idx_chunks_node ON chunks(node_id);
                CREATE TABLE IF NOT EXISTS edges (
                    src_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    dst_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    weight REAL NOT NULL,
                    shared_terms TEXT DEFAULT '',
                    PRIMARY KEY (src_id, dst_id)
                );
                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    mode TEXT NOT NULL,
                    nodes_added INTEGER DEFAULT 0,
                    chunks_added INTEGER DEFAULT 0,
                    edges_built INTEGER DEFAULT 0,
                    loss REAL DEFAULT 0.0,
                    coherence REAL DEFAULT 1.0,
                    duration_ms INTEGER DEFAULT 0,
                    note TEXT DEFAULT ''
                );
            """)

    def emit(self, kind: str, message: str, payload: Optional[Dict[str, Any]] = None):
        with self._lock:
            self._event_seq += 1
            ev = {"id": self._event_seq, "ts": time.time(), "kind": kind, "message": message, "payload": payload or {}}
            self._events.append(ev)
            if len(self._events) > 120:
                self._events = self._events[-120:]

    def get_events(self, since_id: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            return [e for e in self._events if e["id"] > since_id]

    def add_node(
        self,
        *,
        title: str,
        text: str,
        source_type: str = "texto",
        source_path: str = "",
        lang: Optional[str] = None,
        tags: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        thumb_path: str = "",
        is_markdown: bool = False,
        build_edges: bool = True,
        emit_event: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.time()
        clean_title = (title or "Sem Título").strip()[:160]
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Conteúdo vazio.")

        stype = source_type if source_type in SOURCE_TYPES else "texto"
        lang_val = lang or detect_lang(clean_text)
        content_hash = hashlib.sha256(f"{stype}|{clean_title.lower()}|{clean_text[:12000]}".encode("utf-8", "ignore")).hexdigest()

        chunks = chunk_text(clean_text, title=clean_title, is_markdown=is_markdown)
        if not chunks:
            chunks = [{"heading": clean_title, "text": clean_text[:900]}]

        keywords = extract_keywords(clean_text, title=clean_title, top_k=18)
        entities, facts = extract_entities_and_facts(clean_title, clean_text)
        sents = split_sentences(clean_text[:2000])
        summary = " ".join(sents[:2])[:420] if sents else clean_text[:320]

        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT id, title FROM nodes WHERE content_hash = ?", (content_hash,)).fetchone()
            if existing:
                return {"id": existing["id"], "title": existing["title"], "duplicate": True, "chunks": 0, "edges": 0}

            base_w = 1.35 if stype in ("texto", "markdown", "imagem", "pasta") else (1.2 if stype == "auto_treino" else 1.0)
            cur = conn.execute(
                """INSERT INTO nodes (title, source_type, source_path, lang, tags, summary, keywords_json, entities_json, facts_json, metadata_json, thumb_path, chunk_count, char_count, trained_at, weight, content_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (clean_title, stype, source_path, lang_val, tags, summary, json.dumps(keywords, ensure_ascii=False), json.dumps(entities, ensure_ascii=False), json.dumps(facts, ensure_ascii=False), json.dumps(metadata or {}, ensure_ascii=False), thumb_path, len(chunks), len(clean_text), time.time(), base_w, content_hash),
            )
            node_id = int(cur.lastrowid)

            for idx, ch in enumerate(chunks):
                ch_kw = extract_keywords(ch["text"], title=ch["heading"], top_k=10)
                c_cur = conn.execute(
                    "INSERT INTO chunks (node_id, chunk_index, heading, text, keywords_json) VALUES (?, ?, ?, ?, ?)",
                    (node_id, idx, ch["heading"], ch["text"], json.dumps(ch_kw, ensure_ascii=False)),
                )
                chunk_id = int(c_cur.lastrowid)
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, title, heading, text, tags) VALUES (?, ?, ?, ?, ?)",
                    (chunk_id, clean_title, ch["heading"], ch["text"], tags),
                )

            for ent in entities:
                conn.execute(
                    "INSERT INTO entities (name, norm_name, kind, definition, node_id, mentions) VALUES (?, ?, ?, ?, ?, 1)",
                    (ent["name"], ent["norm_name"], ent["kind"], ent["definition"], node_id),
                )

            edges_added = 0
            new_neighbors: List[int] = []
            if build_edges:
                edges_added, new_neighbors = self._link_node_edges(conn, node_id, set(keywords), {e["norm_name"] for e in entities})

            dur_ms = int((time.time() - t0) * 1000)
            if emit_event:
                loss_v = round(max(0.04, 0.35 / (1.0 + math.log1p(len(chunks) + edges_added))), 4)
                coh_v = round(min(0.99, 0.72 + 0.03 * edges_added), 3)
                conn.execute(
                    "INSERT INTO training_runs (created_at, mode, nodes_added, chunks_added, edges_built, loss, coherence, duration_ms, note) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)",
                    (time.time(), stype, len(chunks), edges_added, loss_v, coh_v, dur_ms, clean_title),
                )

        if emit_event:
            self.emit(
                "node_trained",
                f"Treinado ({stype}): {clean_title} (+{len(chunks)} blocos, +{edges_added} filamentos)",
                {"node_id": node_id, "title": clean_title, "source_type": stype, "chunks": len(chunks), "edges": edges_added, "neighbors": new_neighbors[:8]},
            )

        return {"id": node_id, "title": clean_title, "source_type": stype, "duplicate": False, "chunks": len(chunks), "edges": edges_added, "entities": len(entities), "keywords": keywords[:10], "neighbors": new_neighbors[:8]}

    def _link_node_edges(self, conn: sqlite3.Connection, node_id: int, kw_set: set, ent_set: set, max_edges: int = 7) -> Tuple[int, List[int]]:
        if not kw_set and not ent_set:
            return 0, []
        rows = conn.execute("SELECT id, keywords_json, entities_json FROM nodes WHERE id != ? ORDER BY id DESC LIMIT 450", (node_id,)).fetchall()
        scored: List[Tuple[float, int, List[str]]] = []
        for r in rows:
            other_kw = set(json.loads(r["keywords_json"] or "[]"))
            other_ent = {e.get("norm_name", "") for e in json.loads(r["entities_json"] or "[]")}
            shared_kw = kw_set & other_kw
            shared_ent = ent_set & other_ent
            if not shared_kw and not shared_ent:
                continue
            union_len = max(1, len(kw_set | other_kw))
            score = (len(shared_kw) / union_len) + 0.35 * len(shared_ent)
            if score >= 0.08 or len(shared_kw) >= 2 or len(shared_ent) >= 1:
                terms = sorted(list(shared_ent | shared_kw))[:6]
                scored.append((min(1.0, round(score, 4)), int(r["id"]), terms))
        scored.sort(key=lambda x: x[0], reverse=True)
        added = 0
        neighbors: List[int] = []
        for weight, other_id, terms in scored[:max_edges]:
            a, b = (node_id, other_id) if node_id < other_id else (other_id, node_id)
            conn.execute("INSERT OR REPLACE INTO edges (src_id, dst_id, weight, shared_terms) VALUES (?, ?, ?, ?)", (a, b, weight, ", ".join(terms)))
            added += 1
            neighbors.append(other_id)
        return added, neighbors

    def delete_node(self, node_id: int) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id, title, thumb_path FROM nodes WHERE id = ?", (node_id,)).fetchone()
            if not row:
                return False
            chunk_ids = [r["id"] for r in conn.execute("SELECT id FROM chunks WHERE node_id = ?", (node_id,)).fetchall()]
            for cid in chunk_ids:
                conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
            conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
            thumb = row["thumb_path"]
            if thumb and os.path.isfile(thumb):
                try:
                    os.remove(thumb)
                except OSError:
                    pass
        self.emit("node_deleted", f"Fonte removida do núcleo: {row['title']}", {"node_id": node_id})
        return True

    def reindex_node(self, node_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
            if not row:
                return None
            chunks = conn.execute("SELECT id, heading, text FROM chunks WHERE node_id = ? ORDER BY chunk_index", (node_id,)).fetchall()
            full_text = "\n\n".join(c["text"] for c in chunks)
            keywords = extract_keywords(full_text, title=row["title"], top_k=18)
            entities, facts = extract_entities_and_facts(row["title"], full_text)
            conn.execute("UPDATE nodes SET keywords_json = ?, entities_json = ?, facts_json = ?, trained_at = ? WHERE id = ?", (json.dumps(keywords, ensure_ascii=False), json.dumps(entities, ensure_ascii=False), json.dumps(facts, ensure_ascii=False), time.time(), node_id))
            conn.execute("DELETE FROM entities WHERE node_id = ?", (node_id,))
            for ent in entities:
                conn.execute("INSERT INTO entities (name, norm_name, kind, definition, node_id, mentions) VALUES (?, ?, ?, ?, ?, 1)", (ent["name"], ent["norm_name"], ent["kind"], ent["definition"], node_id))
            conn.execute("DELETE FROM edges WHERE src_id = ? OR dst_id = ?", (node_id, node_id))
            edges_added, _ = self._link_node_edges(conn, node_id, set(keywords), {e["norm_name"] for e in entities})
        self.emit("node_reindexed", f"Nó re-indexado: {row['title']} ({edges_added} filamentos)", {"node_id": node_id})
        return {"id": node_id, "title": row["title"], "edges": edges_added, "entities": len(entities)}

    def optimize_core(self) -> Dict[str, Any]:
        t0 = time.time()
        with self._lock, self._connect() as conn:
            nodes = conn.execute("SELECT id, title, keywords_json, entities_json, source_type FROM nodes ORDER BY id DESC LIMIT 600").fetchall()
            total_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            inv: Dict[str, List[int]] = defaultdict(list)
            node_kw: Dict[int, set] = {}
            for r in nodes:
                nid = int(r["id"])
                kws = set(json.loads(r["keywords_json"] or "[]"))
                node_kw[nid] = kws
                for k in kws:
                    inv[k].append(nid)
            df = {k: len(v) for k, v in inv.items()}
            n_docs = max(1, len(nodes))
            idf = {k: math.log((n_docs + 1) / (c + 1)) + 1.0 for k, c in df.items()}
            conn.execute("DELETE FROM edges")
            edges_built = 0
            for r in nodes:
                nid = int(r["id"])
                cand_scores: Dict[int, float] = defaultdict(float)
                cand_terms: Dict[int, List[str]] = defaultdict(list)
                for k in node_kw[nid]:
                    if df.get(k, 0) > 65:
                        continue
                    w = idf.get(k, 1.0)
                    for other in inv[k]:
                        if other != nid:
                            cand_scores[other] += w
                            if len(cand_terms[other]) < 5:
                                cand_terms[other].append(k)
                for other, raw_s in sorted(cand_scores.items(), key=lambda x: x[1], reverse=True)[:6]:
                    if raw_s < 2.2:
                        continue
                    a, b = (nid, other) if nid < other else (other, nid)
                    norm_w = min(1.0, round(raw_s / 14.0, 4))
                    conn.execute("INSERT OR IGNORE INTO edges (src_id, dst_id, weight, shared_terms) VALUES (?, ?, ?, ?)", (a, b, norm_w, ", ".join(cand_terms[other])))
                    edges_built += 1
            deg_rows = conn.execute("SELECT id, COUNT(*) as deg FROM (SELECT src_id AS id FROM edges UNION ALL SELECT dst_id AS id FROM edges) GROUP BY id").fetchall()
            deg_map = {int(r["id"]): int(r["deg"]) for r in deg_rows}
            for r in nodes:
                nid = int(r["id"])
                base = 1.35 if r["source_type"] in ("texto", "markdown", "imagem", "pasta") else (1.2 if r["source_type"] == "auto_treino" else 1.0)
                w = round(base + min(1.5, 0.12 * deg_map.get(nid, 0)), 3)
                conn.execute("UPDATE nodes SET weight = ? WHERE id = ?", (w, nid))
            dur_ms = int((time.time() - t0) * 1000)
            loss = round(max(0.025, 0.42 / (1.0 + math.log1p(total_nodes + edges_built * 0.2))), 4)
            coherence = round(min(0.995, 0.65 + 0.34 * (len(deg_map) / max(1, len(nodes)))), 3)
            conn.execute("INSERT INTO training_runs (created_at, mode, nodes_added, chunks_added, edges_built, loss, coherence, duration_ms, note) VALUES (?, 'otimizacao', 0, 0, ?, ?, ?, ?, ?)", (time.time(), edges_built, loss, coherence, dur_ms, f"Otimização sináptica ({total_nodes} nós, {total_chunks} blocos)"))
        res = {"total_nodes": total_nodes, "total_chunks": total_chunks, "edges_built": edges_built, "loss": loss, "coherence": coherence, "duration_ms": dur_ms}
        self.emit("core_optimized", f"Núcleo otimizado: {edges_built} filamentos sinápticos | perda {loss} | coerência {int(coherence*100)}%", res)
        return res

    def seed_from_corpus(self, max_files: int = 240) -> Dict[str, Any]:
        if not self.corpus_dir or not self.corpus_dir.exists():
            return {"added": 0, "skipped": 0}
        with self._lock, self._connect() as conn:
            existing_corpus = conn.execute("SELECT COUNT(*) FROM nodes WHERE source_type = 'corpus'").fetchone()[0]
        if existing_corpus >= 80:
            return {"added": 0, "skipped": existing_corpus, "already_seeded": True}
        priority_files: List[Path] = []
        for sub in ("pt", "en"):
            d = self.corpus_dir / sub
            if d.exists():
                priority_files.extend(sorted(d.glob("*.txt")))
                priority_files.extend(sorted(d.glob("*.md")))
        wiki_candidates: List[Path] = []
        for sub in ("pt/wiki", "en/wiki"):
            d = self.corpus_dir / sub
            if d.exists():
                files = sorted(d.glob("*.txt"))
                step = max(1, len(files) // (max_files // 2))
                wiki_candidates.extend(files[::step][: max_files // 2])
        all_files = (priority_files + wiki_candidates)[:max_files]
        added = 0
        for p in all_files:
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore").strip()
                if len(raw) < 180:
                    continue
                rel = str(p.relative_to(self.corpus_dir)).replace("\\", "/")
                lang = "en" if rel.startswith("en/") else "pt"
                title = p.stem.replace("_", " ").strip()
                r = self.add_node(title=title, text=raw[:14000], source_type="corpus", source_path=str(p), lang=lang, tags=f"corpus,{lang}", build_edges=False, emit_event=False)
                if not r.get("duplicate"):
                    added += 1
            except Exception:
                continue
        if added > 0:
            self.optimize_core()
        return {"added": added, "total_considered": len(all_files)}

    def search(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        q_tokens = tokenize(q)
        if not q_tokens:
            q_tokens = re.findall(r"[a-zA-Z0-9À-ÿ]+", q.lower())[:6]
        if not q_tokens:
            return []
        fts_query = " OR ".join(f'"{t}"*' for t in q_tokens[:10])
        hits: List[Dict[str, Any]] = []
        with self._lock, self._connect() as conn:
            try:
                rows = conn.execute(
                    """SELECT c.id AS chunk_id, c.node_id, c.heading, c.text, n.title, n.source_type, n.lang, n.tags, n.thumb_path, n.weight, n.metadata_json, bm25(chunks_fts, 4.0, 2.5, 1.0, 2.0) AS rank
                       FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid JOIN nodes n ON n.id = c.node_id
                       WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?""",
                    (fts_query, limit * 4),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            q_set = set(q_tokens)
            for r in rows:
                body_toks = set(tokenize(r["title"] + " " + r["heading"] + " " + r["text"][:600]))
                overlap = len(q_set & body_toks) / max(1, len(q_set))
                bm25_score = max(0.0, -float(r["rank"]))
                title_bonus = 1.8 if any(t in normalize_text(r["title"]) for t in q_tokens) else 0.0
                type_boost = 1.35 if r["source_type"] in ("texto", "markdown", "imagem", "pasta") else (1.15 if r["source_type"] == "auto_treino" else 1.0)
                lang_boost = 1.18 if r["lang"] == detect_lang(q) else 0.92
                score = (bm25_score * 0.45 + overlap * 4.2 + title_bonus) * type_boost * lang_boost * min(1.6, float(r["weight"] or 1.0))
                hits.append({
                    "chunk_id": r["chunk_id"], "node_id": r["node_id"], "title": r["title"], "heading": r["heading"],
                    "text": r["text"], "source_type": r["source_type"], "lang": r["lang"], "tags": r["tags"],
                    "thumb_path": r["thumb_path"], "metadata": json.loads(r["metadata_json"] or "{}"), "score": round(score, 3),
                })
        hits.sort(key=lambda x: x["score"], reverse=True)
        out: List[Dict[str, Any]] = []
        per_node: Counter = Counter()
        for h in hits:
            if per_node[h["node_id"]] >= 2:
                continue
            per_node[h["node_id"]] += 1
            out.append(h)
            if len(out) >= limit:
                break
        return out

    def lookup_entity(self, query: str) -> Optional[Dict[str, Any]]:
        norm_q = normalize_text(query)
        m = re.search(r"(?:quem\s+(?:e|foi)|o\s+que\s+(?:e|foi|sao|significa)|who\s+(?:is|was)|what\s+(?:is|was|are))\s+([a-z0-9\s\-]{2,48})", norm_q)
        target = m.group(1).strip(" ?.!,:;") if m else norm_q.strip(" ?.!,:;")
        if len(target) < 2:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """SELECT e.name, e.kind, e.definition, e.node_id, n.title, n.source_type FROM entities e JOIN nodes n ON n.id = e.node_id
                   WHERE e.norm_name = ? OR e.norm_name LIKE ? ORDER BY CASE WHEN e.norm_name = ? THEN 0 ELSE 1 END, LENGTH(e.definition) DESC LIMIT 1""",
                (target, f"%{target}%", target),
            ).fetchone()
            return dict(row) if row else None

    def answer(self, query: str, history: Optional[List[Dict[str, str]]] = None, legacy_agent: Any = None) -> Dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"reply": "Mande uma pergunta ou comando para o ConsAlex!", "sources": [], "mode": "system"}
        q_lang = detect_lang(q)
        norm_q = normalize_text(q)
        if norm_q in ("oi", "ola", "eae", "fala", "salve", "hello", "hi", "hey", "bom dia", "boa tarde", "boa noite"):
            st = self.get_stats()
            if q_lang == "en":
                reply = f"Hey! ConsAlex Neural Core is online with **{st['total_nodes']} trained nodes** and **{st['total_edges']} active filaments**. Ask me anything, feed me text/Markdown/folders/images, or turn on Auto-Train!"
            else:
                reply = f"Salve! O Núcleo Neural do ConsAlex está ativo com **{st['total_nodes']} nós treinados** e **{st['total_edges']} filamentos sinápticos**. Pode perguntar qualquer coisa, alimentar texto/Markdown/pastas/imagens ou ligar o Auto-Treino!"
            return {"reply": reply, "sources": [], "mode": "greeting"}
        if any(p in norm_q for p in ("o que voce sabe", "quantos nos", "status do nucleo", "como esta o treino")):
            st = self.get_stats()
            by_t = ", ".join(f"{k}: {v}" for k, v in st["by_type"].items())
            reply = f"Atualmente meu núcleo neural tem **{st['total_nodes']} fontes treinadas**, **{st['total_chunks']} blocos indexados**, **{st['total_entities']} entidades/conceitos** e **{st['total_edges']} filamentos conectados** (Energia do Núcleo: **{st['growth_level']}%**).\n\nDistribuição por tipo: {by_t}."
            return {"reply": reply, "sources": [], "mode": "status"}
        math_ans = _try_safe_math(q)
        if math_ans:
            return {"reply": math_ans, "sources": [{"id": 0, "title": "Calculadora Neural", "source_type": "texto", "score": 1.0}], "mode": "tool:calcular"}
        legacy_res = None
        if legacy_agent is not None:
            try:
                legacy_res = legacy_agent.run(q, history=())
            except Exception:
                legacy_res = None
        if legacy_res and legacy_res.get("tool") in ("calcular", "data_hora", "abrir", "abrir_arquivo", "memoria"):
            return {"reply": legacy_res.get("text", ""), "sources": [{"id": 0, "title": f"Ferramenta: {legacy_res.get('tool')}", "source_type": "corpus", "score": 1.0}], "mode": f"tool:{legacy_res.get('tool')}"}
        hits = self.search(q, limit=6)
        ent = self.lookup_entity(q)
        sources_out: List[Dict[str, Any]] = []
        seen_src = set()
        for h in hits[:4]:
            if h["node_id"] not in seen_src:
                seen_src.add(h["node_id"])
                sources_out.append({"id": h["node_id"], "title": h["title"], "source_type": h["source_type"], "score": h["score"]})
        top_score = hits[0]["score"] if hits else 0.0
        legacy_text = (legacy_res or {}).get("text", "").strip()
        legacy_conf = float((legacy_res or {}).get("confidence") or 0.0)
        parts: List[str] = []
        used_mode = "neural_core"
        if top_score >= 2.6 or (hits and hits[0]["source_type"] in ("texto", "markdown", "imagem", "pasta", "auto_treino")):
            if ent and ent.get("definition") and ent["node_id"] in seen_src:
                cleaned_def = _clean_display_sentence(ent["definition"])
                if cleaned_def:
                    parts.append(cleaned_def)
            q_toks = set(tokenize(q))
            picked_sents: List[str] = []
            seen_norm = set(normalize_text(p)[:60] for p in parts)
            for h in hits[:3]:
                if h["source_type"] == "imagem":
                    meta = h.get("metadata") or {}
                    dims = f"{meta.get('width', '?')}x{meta.get('height', '?')}"
                    colors = ", ".join(c.get("name", "") for c in meta.get("colors", [])[:3] if c.get("name"))
                    ocr_txt = (meta.get("ocr_text") or "").strip()
                    img_desc = f"**Imagem [{h['title']}]** ({dims}" + (f", cores: {colors}" if colors else "") + ")"
                    if ocr_txt:
                        img_desc += f" — texto detectado por OCR: \"{ocr_txt[:280]}\""
                    elif h["text"]:
                        img_desc += f" — {h['text'][:240]}"
                    picked_sents.append(img_desc)
                    continue
                sents = split_sentences(h["text"]) or [h["text"][:320]]
                scored_s = []
                for idx, s in enumerate(sents[:12]):
                    ov = len(q_toks & set(tokenize(s)))
                    scored_s.append((ov + (0.6 if idx == 0 else 0.0), s))
                scored_s.sort(key=lambda x: x[0], reverse=True)
                for _, s in scored_s[:2]:
                    key = normalize_text(s)[:60]
                    if key not in seen_norm and len(s) >= 20:
                        seen_norm.add(key)
                        cs = _clean_display_sentence(s)
                        if len(cs) >= 20:
                            picked_sents.append(cs)
            if picked_sents:
                if not parts:
                    parts.append(picked_sents[0])
                    if len(picked_sents) > 1:
                        parts.append("\n" + "\n".join(f"• {s}" for s in picked_sents[1:4]))
                else:
                    parts.append("\n" + "\n".join(f"• {s}" for s in picked_sents[:3]))
            if not parts and legacy_text:
                parts.append(legacy_text)
                used_mode = "hybrid_legacy"
        elif legacy_text and legacy_conf >= 0.25:
            parts.append(legacy_text)
            used_mode = "consalex_corpus"
        elif hits:
            parts.append(hits[0]["text"][:520])
            used_mode = "neural_core_fallback"
        elif legacy_text:
            parts.append(legacy_text)
            used_mode = "consalex_fallback"
        else:
            if q_lang == "en":
                parts.append("I don't have trained data on that topic yet. Feed me a text, Markdown, folder, image, or turn on **Auto-Train** so the core can learn it!")
            else:
                parts.append("Ainda não tenho dados treinados sobre isso no núcleo. Você pode me alimentar com texto, Markdown, uma pasta, imagem ou ativar o **Auto-Treino** pra eu aprender sobre novos assuntos!")
            used_mode = "no_match"
        return {"reply": "\n".join(parts).strip(), "sources": sources_out, "mode": used_mode}

    def get_stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            total_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            total_edges = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            total_entities = conn.execute("SELECT COUNT(DISTINCT norm_name) FROM entities").fetchone()[0]
            total_chars = conn.execute("SELECT COALESCE(SUM(char_count), 0) FROM nodes").fetchone()[0]
            by_type_rows = conn.execute("SELECT source_type, COUNT(*) AS c FROM nodes GROUP BY source_type").fetchall()
            by_type = {t: 0 for t in SOURCE_TYPES}
            for r in by_type_rows:
                by_type[r["source_type"]] = int(r["c"])
            runs = [dict(r) for r in conn.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT 18").fetchall()]
        growth_level = min(100, int(12 + 22 * math.log1p(total_nodes)))
        return {"total_nodes": int(total_nodes), "total_chunks": int(total_chunks), "total_edges": int(total_edges), "total_entities": int(total_entities), "total_chars": int(total_chars), "by_type": by_type, "growth_level": growth_level, "recent_runs": runs}

    def get_graph(self, limit: int = 160, source_type: str = "all", query: str = "") -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            where, params = [], []
            if source_type and source_type != "all":
                where.append("source_type = ?")
                params.append(source_type)
            if query:
                where.append("(title LIKE ? OR tags LIKE ? OR keywords_json LIKE ?)")
                like = f"%{query}%"
                params.extend([like, like, like])
            clause = ("WHERE " + " AND ".join(where)) if where else ""
            order = """ORDER BY CASE source_type WHEN 'imagem' THEN 0 WHEN 'texto' THEN 1 WHEN 'markdown' THEN 2 WHEN 'pasta' THEN 3 WHEN 'auto_treino' THEN 4 ELSE 5 END, trained_at DESC, weight DESC"""
            rows = conn.execute(f"SELECT id, title, source_type, lang, chunk_count, char_count, weight, trained_at, summary, thumb_path FROM nodes {clause} {order} LIMIT ?", (*params, limit)).fetchall()
            nodes_out, id_set = [], set()
            for r in rows:
                nid = int(r["id"])
                id_set.add(nid)
                nodes_out.append({"id": nid, "title": r["title"], "source_type": r["source_type"], "lang": r["lang"], "chunks": int(r["chunk_count"]), "chars": int(r["char_count"]), "weight": float(r["weight"]), "trained_at": float(r["trained_at"]), "summary": (r["summary"] or "")[:160], "has_thumb": bool(r["thumb_path"])})
            edges_out = []
            if id_set:
                ph = ",".join("?" for _ in id_set)
                id_list = list(id_set)
                for e in conn.execute(f"SELECT src_id, dst_id, weight, shared_terms FROM edges WHERE src_id IN ({ph}) AND dst_id IN ({ph}) ORDER BY weight DESC LIMIT 420", (*id_list, *id_list)).fetchall():
                    edges_out.append({"src": int(e["src_id"]), "dst": int(e["dst_id"]), "weight": float(e["weight"]), "terms": e["shared_terms"] or ""})
        return {"nodes": nodes_out, "edges": edges_out, "stats": self.get_stats()}

    def list_nodes(self, source_type: str = "all", query: str = "", limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            where, params = [], []
            if source_type and source_type != "all":
                where.append("source_type = ?")
                params.append(source_type)
            if query:
                where.append("(title LIKE ? OR tags LIKE ? OR summary LIKE ? OR keywords_json LIKE ?)")
                like = f"%{query}%"
                params.extend([like, like, like, like])
            clause = ("WHERE " + " AND ".join(where)) if where else ""
            total = conn.execute(f"SELECT COUNT(*) FROM nodes {clause}", params).fetchone()[0]
            rows = conn.execute(f"SELECT id, title, source_type, source_path, lang, tags, summary, chunk_count, char_count, weight, trained_at, thumb_path, keywords_json FROM nodes {clause} ORDER BY trained_at DESC, id DESC LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
            items = []
            for r in rows:
                thumb_name = os.path.basename(r["thumb_path"]) if r["thumb_path"] else ""
                items.append({"id": int(r["id"]), "title": r["title"], "source_type": r["source_type"], "source_path": r["source_path"], "lang": r["lang"], "tags": r["tags"], "summary": r["summary"], "chunks": int(r["chunk_count"]), "chars": int(r["char_count"]), "weight": float(r["weight"]), "trained_at": float(r["trained_at"]), "thumb_url": f"/api/thumbs/{thumb_name}" if thumb_name else "", "keywords": json.loads(r["keywords_json"] or "[]")[:8]})
        return {"total": int(total), "items": items}

    def get_node_detail(self, node_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
            if not r:
                return None
            chunks = [dict(c) for c in conn.execute("SELECT id, chunk_index, heading, text FROM chunks WHERE node_id = ? ORDER BY chunk_index", (node_id,)).fetchall()]
            neighbors = [dict(n) for n in conn.execute("SELECT n.id, n.title, n.source_type, e.weight, e.shared_terms FROM edges e JOIN nodes n ON n.id = CASE WHEN e.src_id = ? THEN e.dst_id ELSE e.src_id END WHERE e.src_id = ? OR e.dst_id = ? ORDER BY e.weight DESC LIMIT 16", (node_id, node_id, node_id)).fetchall()]
            thumb_name = os.path.basename(r["thumb_path"]) if r["thumb_path"] else ""
            return {"id": int(r["id"]), "title": r["title"], "source_type": r["source_type"], "source_path": r["source_path"], "lang": r["lang"], "tags": r["tags"], "summary": r["summary"], "keywords": json.loads(r["keywords_json"] or "[]"), "entities": json.loads(r["entities_json"] or "[]"), "facts": json.loads(r["facts_json"] or "[]"), "metadata": json.loads(r["metadata_json"] or "{}"), "thumb_url": f"/api/thumbs/{thumb_name}" if thumb_name else "", "chunks": chunks, "neighbors": neighbors, "chunk_count": int(r["chunk_count"]), "char_count": int(r["char_count"]), "weight": float(r["weight"]), "trained_at": float(r["trained_at"])}

    def list_entities(self, query: str = "", limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if query:
                like = f"%{normalize_text(query)}%"
                rows = conn.execute("SELECT e.name, e.kind, e.definition, e.node_id, n.title AS source_title, n.source_type, COUNT(*) AS refs FROM entities e JOIN nodes n ON n.id = e.node_id WHERE e.norm_name LIKE ? OR e.definition LIKE ? GROUP BY e.norm_name ORDER BY refs DESC, LENGTH(e.definition) DESC LIMIT ?", (like, like, limit)).fetchall()
            else:
                rows = conn.execute("SELECT e.name, e.kind, e.definition, e.node_id, n.title AS source_title, n.source_type, COUNT(*) AS refs FROM entities e JOIN nodes n ON n.id = e.node_id GROUP BY e.norm_name ORDER BY refs DESC, LENGTH(e.definition) DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def export_snapshot(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            nodes = [dict(r) for r in conn.execute("SELECT id, title, source_type, lang, tags, summary, keywords_json, facts_json, chunk_count, char_count, trained_at FROM nodes ORDER BY id DESC").fetchall()]
            edges = [dict(r) for r in conn.execute("SELECT src_id, dst_id, weight, shared_terms FROM edges").fetchall()]
        return {"exported_at": time.time(), "stats": self.get_stats(), "nodes": nodes, "edges": edges}
