"""Importa arquivos para o corpus: .txt, .md, .html/.htm, .dlg.

Cada arquivo vira um .txt (ou .dlg) limpo em corpus/<idioma>/importados/.
O idioma é detectado pelo classificador Naive Bayes do modelo (se já treinado).
HTML: tira script/style/menus, usa <title>/<h1>/<h2> como títulos de documento
e remove marcas tipo [1] e [editar] (útil para páginas salvas da Wikipedia).
"""
import re
from html.parser import HTMLParser
from pathlib import Path

from .corpus import parse_dialogue, parse_knowledge

SUPPORTED = {".txt", ".md", ".markdown", ".html", ".htm", ".xhtml", ".dlg"}
MAX_BYTES = 25 * 1024 * 1024


def read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ HTML ---

class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg",
            "button", "select", "template", "iframe", "sup"}
    BLOCK = {"p", "div", "section", "article", "li", "ul", "ol", "table", "tr", "br", "blockquote",
             "pre", "dd", "dt", "figcaption", "h3", "h4", "h5", "h6", "main"}
    HEAD = {"h1", "h2"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0
        self.title = ""
        self._in_title = False
        self._in_head = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.HEAD and not self.skip:
            self.out.append("\n\n# ")
            self._in_head = True
        elif tag in self.BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.HEAD:
            self._in_head = False
            self.out.append("\n\n")
        elif tag in self.BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.out.append(" ".join(data.split()) if self._in_head else data)


def html_to_text(html):
    p = _HTMLText()
    p.feed(html)
    text = "".join(p.out)
    text = re.sub(r"\[(?:\d+|editar|edit|editar código-fonte|carece de fontes\?|nota \d+)\]", "", text,
                  flags=re.I)
    lines = [" ".join(l.split()) for l in text.splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    text = re.sub(r"^#\s*$", "", text, flags=re.M)
    title = " ".join(p.title.split())
    title = re.split(r"\s[–—|-]\s", title)[0].strip() if title else ""
    return title, text


# -------------------------------------------------------------- Markdown ---

def markdown_to_text(md):
    out, in_code = [], False
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^#{1,2}\s+(.*)", s)
        if m:
            out += ["", "# " + m.group(1).strip(), ""]
            continue
        s = re.sub(r"^#{3,}\s+", "", s)
        s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
        s = re.sub(r"[*_`>]+", "", s)
        s = re.sub(r"^\s*[-+]\s+", "", s)
        out.append(s)
    return "\n".join(out)


# ---------------------------------------------------------------- import ---

def _safe(name):
    s = re.sub(r"[^\w\- ]+", "", name, flags=re.UNICODE).strip().replace(" ", "_")
    return s[:70] or "arquivo"


def _unique(path):
    if not path.exists():
        return path
    i = 2
    while True:
        cand = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not cand.exists():
            return cand
        i += 1


BIG_TEXT = 100_000          # acima disso, texto sem títulos ganha títulos detectados
SECTION_MAX = 60_000        # seções maiores que isso viram "parte 1", "parte 2"...


def _promote_headings(text):
    """Texto puro grande: linha curta, sozinha no parágrafo e sem pontuação final vira título."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        line = para.strip()
        if ("\n" not in line and 0 < len(line.split()) <= 8 and len(line) <= 70
                and not re.search(r"[.!?;,:]$", line) and line[:1].isupper()):
            out.append("# " + line)
        else:
            out.append(para)
    return "\n\n".join(out)


def _split_big_sections(text):
    """Quebra seções enormes em partes (cada parte vira um documento com seu título).
    Um texto de 15 MB num documento só estragaria o IDF por assunto e o viés de abertura."""
    pieces = re.split(r"(?m)^(# .+)$", text)
    out = [pieces[0]]
    for i in range(1, len(pieces), 2):
        head = pieces[i]
        body = pieces[i + 1] if i + 1 < len(pieces) else ""
        if len(body) <= SECTION_MAX:
            out += [head, body]
            continue
        chunk, size, part = [], 0, 1
        for para in re.split(r"\n\s*\n", body):
            chunk.append(para)
            size += len(para)
            if size >= SECTION_MAX:
                out += [f"{head} (parte {part})", "\n\n" + "\n\n".join(chunk) + "\n\n"]
                chunk, size, part = [], 0, part + 1
        if chunk:
            out += [f"{head} (parte {part})" if part > 1 else head, "\n\n" + "\n\n".join(chunk) + "\n\n"]
    return "".join(out)


def convert(path):
    """Converte um arquivo em (titulo, texto_do_corpus, extensão_destino)."""
    path = Path(path)
    ext = path.suffix.lower()
    raw = read_text(path)
    stem_title = path.stem.replace("_", " ").replace("-", " ").strip().title()
    if ext == ".dlg":
        return stem_title, raw, ".dlg"
    if ext in (".html", ".htm", ".xhtml"):
        title, text = html_to_text(raw)
        title = title or stem_title
    elif ext in (".md", ".markdown"):
        title, text = stem_title, markdown_to_text(raw)
    else:
        title = stem_title
        # Vários "# Título" já no .txt = corpus multi-documento (ex.: dump da Wikipedia).
        # Não trata como Markdown nem prefixa o primeiro título nos demais
        # (senão vira "Autoconsciência: Discord").
        already_corpus = len(re.findall(r"^# .+$", raw, flags=re.M)) >= 2
        if already_corpus:
            text = raw
        else:
            # .txt com cara de Markdown ("## Seção", "**negrito**") é tratado como Markdown
            text = markdown_to_text(raw) if re.search(r"^#{1,6}\s+\S", raw, flags=re.M) else raw
            if len(text) > BIG_TEXT and not re.search(r"^# ", text, flags=re.M):
                text = _promote_headings(text)
    if not re.match(r"\s*(//.*\n\s*)*# ", text):
        text = f"# {title}\n\n{text}"
    text = _split_big_sections(text)
    heads = re.findall(r"^# (.+)$", text, flags=re.M)
    already_corpus = ext == ".txt" and len(re.findall(r"^# .+$", raw, flags=re.M)) >= 2
    # Subseções herdam o assunto só em um documento só (HTML/MD): "# Alimentação"
    # vira "# Capivara: Alimentação". Corpus com muitos artigos independentes fica intacto.
    if heads and not already_corpus:
        main = heads[0].strip()
        text = re.sub(r"^# (.+)$", lambda m: m.group(0) if m.group(1).strip() == main or main.lower()
                      in m.group(1).lower() else f"# {main}: {m.group(1).strip()}", text, flags=re.M)
    return title, text.strip() + "\n", ".txt"


def import_file(path, corpus_dir, langid=None):
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"tipo não suportado: {path.name} (use {', '.join(sorted(SUPPORTED))})")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"arquivo grande demais: {path.name}")
    title, text, out_ext = convert(path)
    lang = "pt"
    if langid is not None:
        step = max(1, len(text) // 8)
        sample = " ".join(text[i:i + 600] for i in range(0, len(text), step))
        lang = langid.predict(sample)[0]
    if out_ext == ".dlg":
        blocks = parse_dialogue(text)
        n_sent, n_docs = sum(len(b["answers"]) for b in blocks), len(blocks)
    else:
        docs = parse_knowledge(text, title)
        n_sent, n_docs = sum(len(p) for d in docs for p in d["paragraphs"]), len(docs)
    if n_sent == 0:
        raise ValueError(f"não achei texto aproveitável em {path.name}")
    dest = _unique(Path(corpus_dir) / lang / "importados" / (_safe(path.stem) + out_ext))
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = f"// importado de: {path.name}\n"
    dest.write_text(header + text, encoding="utf-8")
    return {"dest": dest, "title": title, "lang": lang, "chars": len(text), "sentences": n_sent,
            "docs": n_docs, "kind": "diálogo" if out_ext == ".dlg" else "conhecimento", "text": text}


_DESCRIBE_CACHE = {}


def describe(path, light=False):
    """Lê um arquivo que já está no corpus e conta o que tem nele (sem copiar nada).
    light=True: usa cache por (arquivo, data de modificação) e não devolve o texto."""
    path = Path(path)
    if light:
        key = (str(path), path.stat().st_mtime)
        if key not in _DESCRIBE_CACHE:
            info = describe(path)
            info.pop("text", None)
            _DESCRIBE_CACHE[key] = info
        return dict(_DESCRIBE_CACHE[key])
    text = read_text(path)
    if path.suffix == ".dlg":
        blocks = parse_dialogue(text)
        return {"title": path.stem, "text": text, "kind": "diálogo", "docs": len(blocks),
                "sentences": sum(len(b["answers"]) for b in blocks), "chars": len(text)}
    docs = parse_knowledge(text, path.stem.replace("_", " "))
    return {"title": docs[0]["title"] if docs else path.stem, "text": text, "kind": "conhecimento",
            "docs": len(docs), "sentences": sum(len(p) for d in docs for p in d["paragraphs"]),
            "chars": len(text)}


def list_imported(corpus_dir):
    """Arquivos que vieram de fora (importados e Wikipedia)."""
    root = Path(corpus_dir)
    files = [p for sub in ("importados", "wiki") for p in root.glob(f"*/{sub}/*") if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def remove_imported(path, corpus_dir):
    path, root = Path(path).resolve(), Path(corpus_dir).resolve()
    if root not in path.parents or path.parent.name not in ("importados", "wiki"):
        raise ValueError("só dá pra remover arquivos importados")
    path.unlink()

