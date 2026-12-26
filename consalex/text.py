"""Tokenização e normalização de texto, sem bibliotecas externas.

Duas "visões" do mesmo texto:
  - terms(): chaves de busca — minúsculas, sem acento, com um stemming bem leve.
    Usado pelos índices (BM25, TF-IDF, embeddings).
  - surface_tokens(): palavras como aparecem (com acento) + pontuação.
    Usado pelo modelo de n-gramas, que precisa gerar texto legível.
"""
import re
import sys
import unicodedata

_WORD_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_SURFACE_RE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*|[.,!?;:]")
# Quebra frase depois de . ! ? … quando a próxima começa com maiúscula/número/aspas.
_SENT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"'“(\[]?[A-ZÀ-Ý0-9¿¡])")
_PARA_RE = re.compile(r"\n\s*\n")
_PUNCT = set(".,!?;:")


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize(text):
    return strip_accents(text.lower())


# Sufixos verbais/nominais comuns (pt + en), do mais longo pro mais curto.
_SUFFIXES = ("amente", "mente", "acoes", "acao", "ando", "endo", "indo", "aram", "eram", "iram",
             "ados", "adas", "idos", "idas", "ado", "ada", "ido", "ida", "ing", "ed", "ou", "eu", "iu",
             "ar", "er", "ir")


def stem(word):
    """Stemming leve: plural em -s e alguns sufixos (criou/criado/criar → cri, nasceu/nascido → nasc)."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) >= 5 and not word[-1].isdigit():
        for suf in _SUFFIXES:
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                return word[:-len(suf)]
    return word


def terms(text):
    return [sys.intern(stem(w)) for w in _WORD_RE.findall(normalize(text))]


def surface_tokens(text):
    return _SURFACE_RE.findall(text.lower())


def split_paragraphs(text):
    return [p.strip() for p in _PARA_RE.split(text) if p.strip()]


# Não termina frase depois de abreviação ou inicial ("Sr.", "Dr.", "S. Paulo", "J. R. R. Tolkien")
_ABBREV = {"sr", "sra", "dr", "dra", "prof", "profa", "st", "sto", "sta", "mr", "mrs", "ms", "jr", "vs",
           "etc", "ex", "nº", "no", "pág", "p", "vol", "cap", "séc", "sec", "gen", "cel", "av", "fig",
           "aprox", "cia", "ltda", "inc", "co", "op", "ca", "c"}


def _ends_with_abbrev(piece):
    last = piece.rstrip().rsplit(" ", 1)[-1]
    if not last.endswith("."):
        return False
    word = last[:-1].strip("(\"'“")
    return (len(word) == 1 and word.isalpha()) or word.lower() in _ABBREV


def split_sentences(text):
    flat = " ".join(text.split())
    out = []
    for piece in _SENT_RE.split(flat):
        piece = piece.strip()
        if out and _ends_with_abbrev(out[-1]):
            out[-1] += " " + piece
        elif len(piece) > 1:
            out.append(piece)
    return out


def detokenize(tokens):
    out = ""
    for tok in tokens:
        if tok in _PUNCT or not out:
            out += tok
        else:
            out += " " + tok
    return out[:1].upper() + out[1:]
