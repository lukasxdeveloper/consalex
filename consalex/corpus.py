"""Leitura do corpus de treino.

Estrutura:  corpus/<idioma>/qualquer/coisa.txt  (o 1º nível de pasta é o idioma)

  .txt  = conhecimento. Linhas "# Título" abrem um novo documento; parágrafos
          são separados por linha em branco; linhas "//" são comentários.
  .dlg  = diálogo. Blocos separados por linha em branco:
              > pergunta (uma ou mais variações)
              < resposta (uma ou mais; o bot sorteia)
          Linhas "#" são comentários. Respostas aceitam {hora} e {data}.
"""
from pathlib import Path

from .text import split_paragraphs, split_sentences


def lang_of(path, root):
    parts = Path(path).relative_to(root).parts
    return parts[0].lower() if len(parts) > 1 else "pt"


def parse_knowledge(text, default_title):
    docs = []
    title = default_title
    body = []

    def flush():
        paragraphs = [split_sentences(p) for p in split_paragraphs("\n".join(body))]
        paragraphs = [p for p in paragraphs if p]
        if paragraphs:
            docs.append({"title": title, "paragraphs": paragraphs})

    for line in text.splitlines():
        s = line.strip()
        if s.startswith("//"):
            continue
        if s.startswith("# "):
            flush()
            title, body = s[2:].strip(), []
        else:
            body.append(s)
    flush()
    return docs


def parse_dialogue(text):
    blocks = []
    prompts, answers = [], []

    def flush():
        if prompts and answers:
            blocks.append({"prompts": list(prompts), "answers": list(answers)})
        prompts.clear()
        answers.clear()

    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("#"):
            continue
        elif s.startswith(">"):
            if answers:
                flush()
            prompts.append(s[1:].strip())
        elif s.startswith("<"):
            answers.append(s[1:].strip())
    flush()
    return blocks


def iter_corpus(root):
    """Lê o corpus arquivo por arquivo: → (rel, "docs"|"dialogues", itens). Só um arquivo
    fica na memória por vez (o treinador processa e solta antes de abrir o próximo)."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".txt", ".dlg") or not path.is_file():
            continue
        lang = lang_of(path, root)
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".txt":
            items = parse_knowledge(text, path.stem.replace("_", " ").title())
            kind = "docs"
        else:
            items = parse_dialogue(text)
            kind = "dialogues"
        del text
        for it in items:
            it.update(lang=lang, source=rel)
        yield rel, kind, items


def load_corpus(root):
    root = Path(root)
    docs, dialogues, files = [], [], []
    for path in sorted(root.rglob("*")):
        if path.suffix not in (".txt", ".dlg") or not path.is_file():
            continue
        lang = lang_of(path, root)
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        files.append(rel)
        if path.suffix == ".txt":
            for d in parse_knowledge(text, path.stem.replace("_", " ").title()):
                d.update(lang=lang, source=rel)
                docs.append(d)
        else:
            for b in parse_dialogue(text):
                b.update(lang=lang, source=rel)
                dialogues.append(b)
    return {"docs": docs, "dialogues": dialogues, "files": files}
