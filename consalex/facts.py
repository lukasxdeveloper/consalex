"""Base de fatos: triplas (sujeito, relação, objeto) extraídas das frases no treino.

    "Python é uma linguagem de programação criada por Guido van Rossum."
       → (Python, é, uma linguagem de programação ...)   (Python, criado_por, Guido van Rossum)
    "Sua capital é Brasília"  (no artigo "Brasil")  → (Brasil, capital, Brasília)
    "Alberto Santos Dumont ... nascido em 1873"     → (Alberto Santos Dumont, nasceu_em, 1873)

Extração por padrões (pt/en), sem parser: rápida e previsível. "Ele/Ela/Sua/Seu" no começo
da frase viram o título do artigo. Fica salvo em model/fatos.json.gz e é consultado por
perguntas diretas ("quem criou X", "qual a capital de X", "onde fica X", "quando X nasceu")
e pelo comparar.
"""
import re

from .text import normalize, terms

_ART = r"(?:o|a|os|as|um|uma|the|an?)\s+"
# objeto: até a próxima vírgula/ponto/parêntese/conjunção forte
_OBJ = r"([^,.;:()]{2,80}?)(?=\s*(?:[,.;:()]|$|\s+e\s+(?:é|foi|tem)\b|\s+and\s+(?:is|was)\b))"
_SUBJ = r"([A-ZÀ-Ý0-9][^,.;:()]{0,60}?)"

# (relação, padrão).  Grupo 1 = sujeito, grupo 2 = objeto (ou invertido, ver INVERTED).
PATTERNS = [
    ("capital", rf"^(?:{_ART})?capital (?:de|da|do|of) ([^,.;:()]{{2,50}}?) (?:é|era|is|was) " + _OBJ),
    ("capital", rf"^{_SUBJ},? (?:cuja|whose) capital (?:é|is) " + _OBJ),
    ("criado_por", rf"^{_SUBJ} (?:foi|é|was|is|são|were)\b[^.;()]{{0,90}}?\b(?:criad[oa]s?|desenvolvid[oa]s?|created|"
                   rf"developed|designed|projetad[oa]s?)(?: [^,.;:()]{{0,40}}?)? (?:por|pel[oa]|by) " + _OBJ),
    ("fundado_por", rf"^{_SUBJ} (?:foi|é|was|is|são|were)\b[^.;()]{{0,90}}?\b(?:fundad[oa]s?|founded)"
                    rf"(?: [^,.;:()]{{0,40}}?)? (?:por|pel[oa]|by) " + _OBJ),
    ("inventado_por", rf"^{_SUBJ} (?:foi|é|was|is)\b[^.;()]{{0,90}}?\b(?:inventad[oa]|invented)"
                      rf"(?: [^,.;:()]{{0,30}}?)? (?:por|pel[oa]|by) " + _OBJ),
    ("escrito_por", rf"^{_SUBJ} (?:foi|é|was|is)\b[^.;()]{{0,90}}?\b(?:escrit[oa]|written)"
                    rf"(?: [^,.;:()]{{0,30}}?)? (?:por|pel[oa]|by) " + _OBJ),
    ("descoberto_por", rf"^{_SUBJ} (?:foi|é|was|is)\b[^.;()]{{0,90}}?\b(?:descobert[oa]|discovered)"
                       rf"(?: [^,.;:()]{{0,30}}?)? (?:por|pel[oa]|by) " + _OBJ),
    ("nasceu_em", rf"^{_SUBJ}\b[^.;()]{{0,90}}?\b(?:nasceu|was born|nascid[oa]) (?:em|in|no|na) " + _OBJ),
    ("morreu_em", rf"^{_SUBJ},? (?:morreu|faleceu|died) (?:em|in|no|na) " + _OBJ),
    ("fica_em", rf"^{_SUBJ} (?:fica|está localizad[oa]|localiza-se|se localiza|is located|lies) (?:em|no|na|in|on) " + _OBJ),
    ("é", rf"^{_SUBJ} (?:é|foi|era|is|was) (?:{_ART})" + _OBJ),
]
# "Y criou X" → (X, criado_por, Y)
INVERTED = [
    ("criado_por", rf"^{_SUBJ} (?:criou|criaram|desenvolveu|desenvolveram|inventou|created|invented|developed|"
                   rf"designed) (?:{_ART})?" + _OBJ),
    ("fundado_por", rf"^{_SUBJ} (?:fundou|fundaram|founded|co-founded|cofundou) (?:{_ART})?" + _OBJ),
    ("escrito_por", rf"^{_SUBJ} (?:escreveu|wrote) (?:{_ART})?" + _OBJ),
]
_PRONOUN = re.compile(r"^(?:Ele|Ela|Eles|Elas|Seu|Sua|Seus|Suas|He|She|It|Its|His|Her|They|Their)\b\s*", re.I)
_COMPILED = [(r, re.compile(p)) for r, p in PATTERNS]
_COMPILED_INV = [(r, re.compile(p)) for r, p in INVERTED]

# pergunta → (relação, como achar o sujeito)
QUESTIONS = [
    ("capital", r"(?:qual (?:é |e )?a capital|what is the capital|capital) (?:de|da|do|of) (.+)"),
    ("criado_por", r"(?:quem|who) (?:criou|desenvolveu|created|developed|designed|projetou) (?:o |a |os |as |the )?(.+)"),
    ("fundado_por", r"(?:quem|who) (?:fundou|founded|co-founded) (?:o |a |os |as |the )?(.+)"),
    ("inventado_por", r"(?:quem|who) (?:inventou|invented) (?:o |a |os |as |the )?(.+)"),
    ("escrito_por", r"(?:quem|who) (?:escreveu|wrote) (?:o |a |os |as |the )?(.+)"),
    ("descoberto_por", r"(?:quem|who) (?:descobriu|discovered) (?:o |a |os |as |the )?(.+)"),
    ("nasceu_em", r"(?:quando|onde|when|where) (?:é que )?(?:o |a )?(.+?) (?:nasceu|was born)"),
    ("nasceu_em", r"(?:quando|onde|when|where) (?:nasceu|was) (?:o |a )?(.+?)(?: born)?$"),
    ("morreu_em", r"(?:quando|onde|when|where) (?:o |a )?(.+?) (?:morreu|died)"),
    ("fica_em", r"(?:onde|where) (?:fica|está|is|esta) (?:o |a |os |as |the )?(.+)"),
]


_BY_RELATIONS = {"criado_por", "fundado_por", "inventado_por", "escrito_por", "descoberto_por"}
_VERB_END = re.compile(r"\b(?:is|was|foi|é|e|são|were|been|has|have|tem)$", re.I)


def _person(obj):
    """Do objeto de "por/pelo", fica só com o(s) nome(s) próprio(s): "o engenheiro soviético
    Alexey Pajitnov" → "Alexey Pajitnov";  "Linus Torvalds em 1991" → "Linus Torvalds"."""
    from .qa import _NAME_RE
    names = [m.group(0) for m in _NAME_RE.finditer(obj)]
    names = [n for n in names if n.lower() not in ("o", "a", "the", "em", "in")]
    if not names:
        return obj
    joined = " e ".join(names[:3]) if re.search(r"\b(e|and)\b", obj) else names[0]
    return joined


def _short(obj, words=12):
    w = obj.split()
    return " ".join(w[:words]) + ("…" if len(w) > words else "")


_MID = {"criado_por", "fundado_por", "inventado_por", "escrito_por", "descoberto_por", "nasceu_em"}


def _lead_subject(sentence):
    """Sujeito = tudo antes do primeiro verbo de ligação ou vírgula ("Alberto Santos Dumont foi...")."""
    return re.split(r"\s+(?:é|foi|era|was|is|são|were|nasceu|nascid[oa])\s+|,", sentence, maxsplit=1)[0]


def _clean(x):
    x = re.sub(r"\s+(?:em|in|no ano de)\s+\d{3,4}\b.*$", "", x.strip(), flags=re.I)   # "Microsoft em 1975"
    x = re.sub(r"^\s*(?:o|a|os|as|the)\s+", "", x.strip(" ,.;:\"'“”"), flags=re.I)
    return re.sub(r"\s+", " ", x).strip()


def extract(sentence, title=""):
    """Triplas (sujeito, relação, objeto) de uma frase."""
    s = sentence.strip()
    if _PRONOUN.match(s) and title:
        rest = _PRONOUN.sub("", s)
        if re.match(r"^capital\b", rest, re.I):          # "Sua capital é Brasília"
            m = re.match(r"^capital (?:é|era|is|was) " + _OBJ, rest, re.I)
            return [(title, "capital", _clean(m.group(1)))] if m else []
        s = f"{title} {rest}"
    out = []
    for rel, rx in _COMPILED:
        m = rx.search(s)
        if m:
            subj, obj = _clean(m.group(1)), _clean(m.group(2))
            if rel in _MID:
                subj = _clean(_lead_subject(s))
            if rel in ("nasceu_em", "morreu_em"):
                obj = m.group(2).strip()           # aqui o ano É a resposta: não corta
            if rel in _BY_RELATIONS:
                obj = _person(obj)
            elif rel == "é":
                obj = _short(obj)
            if subj and obj and len(subj.split()) <= 8 and obj.lower() != subj.lower():
                out.append((subj, rel, obj))
    for rel, rx in _COMPILED_INV:
        m = rx.search(s)
        if m:
            agent, thing = _clean(m.group(1)), _clean(m.group(2))
            if _VERB_END.search(agent) or re.match(r"^(?:by|por|pel[oa])\b", thing, re.I):
                continue                       # "Google is founded by..." não é "Google is" criou
            if agent and thing and len(agent.split()) <= 6:
                out.append((thing, rel, _person(agent)))
    m = re.search(r"\b(?:autora?|author) (?:de|do|da|of) " + _OBJ, s)        # "X ..., autor de Dom Casmurro"
    if m:
        author = _clean(_lead_subject(s))
        if author and len(author.split()) <= 6:
            out.append((_clean(m.group(1)), "escrito_por", author))
    return out


class FactBase:
    def __init__(self, facts=None):
        self.facts = facts or []            # [[sujeito, relação, objeto, id_frase], ...]
        self._index = {}
        for i, f in enumerate(self.facts):
            for t in set(terms(f[0])):
                self._index.setdefault(t, []).append(i)

    def __len__(self):
        return len(self.facts)

    def lookup(self, subject, relation=None, k=3):
        """Fatos cujo sujeito bate com `subject` (Jaccard de termos), da relação pedida."""
        q = set(terms(subject))
        if not q:
            return []
        from .qa import _NAME_RE
        seen = {i for t in q for i in self._index.get(t, ())}
        matches = []
        for i in seen:
            s, rel, o, sid = self.facts[i]
            if relation and rel != relation:
                continue
            st = set(terms(s))
            jac = len(q & st) / len(q | st)
            if jac >= (0.5 if len(q) > 1 else 0.99):   # sujeito de 1 palavra: tem que ser igual
                matches.append((jac, i))
        # quantas frases confirmam o mesmo objeto (o corpus "vota")
        support = {}
        for _, i in matches:
            key = normalize(self.facts[i][2])
            support[key] = support.get(key, 0) + 1
        scored = []
        for jac, i in matches:
            s, rel, o, sid = self.facts[i]
            person_like = 1 if rel.endswith("_por") and re.search(r"[A-ZÀ-Ý]\w+\s+[A-ZÀ-Ý]", o) else 0
            scored.append((jac + 0.15 * min(support[normalize(o)], 4) + 0.2 * person_like, -len(o), i))
        scored.sort(reverse=True)
        return [self.facts[i] for _, _, i in scored[:k]]

    @staticmethod
    def parse_question(text):
        """→ (relação, sujeito) se for uma pergunta direta que a base sabe responder."""
        t = normalize(text).strip(" ?!.")
        raw = text.strip(" ?!.")
        for rel, pat in QUESTIONS:
            m = re.search(pat, t)
            if m:
                # pega o sujeito no texto original (com acento), pela mesma posição
                start, end = m.span(1)
                subj = raw[start:end] if len(raw) == len(t) else m.group(1)
                return rel, _clean(subj)
        return None

    def to_dict(self):
        return {"facts": self.facts}

    @classmethod
    def from_dict(cls, d):
        return cls((d or {}).get("facts", []))


RELATION_LABEL = {"é": "é", "capital": "capital", "criado_por": "criado por", "fundado_por": "fundado por",
                  "inventado_por": "inventado por", "escrito_por": "escrito por", "descoberto_por": "descoberto por",
                  "nasceu_em": "nasceu em", "morreu_em": "morreu em", "fica_em": "fica em"}
