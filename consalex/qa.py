"""Perguntas diretas: que TIPO de resposta a pergunta quer, e extrair o trecho exato.

    question_type("quando foi a independência do brasil?")  → "data"
    question_type("quem criou o python?")                    → "pessoa"
    question_type("quem foi santos dumont?")                 → None   (isso é definição)
    extract_answer("...proclamada por Dom Pedro I em 7 de setembro de 1822...", "data", termos)
                                                              → "7 de setembro de 1822"

O tipo também serve na busca: frase que tem algo do tipo pedido sobe, frase que não
tem desce (resolve o "devolve a definição do artigo quando a pergunta era 'quando'").
"""
import re

from .text import normalize, terms

MONTHS = "janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro|" \
         "january|february|march|april|may|june|july|august|september|october|november|december"
NUMBER_WORDS = "dois|duas|três|tres|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|cem|mil|" \
               "two|three|four|five|six|seven|eight|nine|ten|hundred|thousand"

_DATE_RE = re.compile(
    rf"\b(?:\d{{1,2}}(?:º)? de (?:{MONTHS})(?: de \d{{3,4}})?|(?:{MONTHS}) \d{{1,2}}, \d{{4}}|"
    rf"(?:em |in |de )?(?:1[0-9]|20)\d{{2}}(?:\s*(?:a\.?c\.?|d\.?c\.?|bc|ad))?|século [ivxlc]+|[ivxlc]+ century)\b",
    re.I)
_NUM_RE = re.compile(rf"\b(?:\d[\d.,]*\s*(?:mil|milhões|milhão|bilhões|bilhão|million|billion|thousand|%|"
                     rf"por cento|km|quilômetros|metros|anos|years)?|(?:{NUMBER_WORDS}))\b", re.I)
_CONNECT = r"(?:de|da|do|dos|das|van|von|der|del|e|y|di|du|la|le|of|the)"
_NAME_RE = re.compile(rf"\b[A-ZÀ-Ý][\wÀ-ÿ'’-]+(?:\s+(?:{_CONNECT}\s+)?(?:[A-Z]\.\s+)?[A-ZÀ-Ý][\wÀ-ÿ'’-]+)*")

# (padrão da pergunta, tipo).  A ordem importa: o primeiro que casa vence.
_TYPES = [
    (r"\b(quem|who)\s+(foi|é|e|era|is|was|são|sao)\s+(o|a|os|as|the)?\s*(primeir|últim|ultim|maior|melhor|first|last)", "pessoa"),
    (r"\b(quem|who)\s+(foi|é|e|era|is|was|são|sao)\b", None),            # "quem foi X" = definição
    (r"\b(quem|who|whom)\b", "pessoa"),
    (r"\b(quando|when|em que ano|em qual ano|que ano|what year|which year|que dia|qual dia|que data|qual data)\b", "data"),
    (r"\b(quantos|quantas|quanto|how many|how much|qual a velocidade|qual o tamanho|qual a altura|"
     r"qual a população|qual a idade)\b", "numero"),
    (r"\b(onde|where|em que lugar|em que país|em que cidade|qual a capital|what is the capital|capital of|capital da|capital do|capital de)\b", "lugar"),
]


def question_type(text):
    t = text.lower()
    for pat, typ in _TYPES:
        if re.search(pat, t):
            return typ
    return None


def _spans(sentence, qtype):
    if qtype == "data":
        return [m for m in _DATE_RE.finditer(sentence)]
    if qtype == "numero":
        return [m for m in _NUM_RE.finditer(sentence) if re.search(r"\d|" + NUMBER_WORDS, m.group(0), re.I)]
    if qtype in ("pessoa", "lugar"):
        return [m for m in _NAME_RE.finditer(sentence)]
    return []


def candidates(sentence, qtype, q_terms):
    """Trechos do tipo pedido na frase, tirando o que já está na pergunta."""
    qset = set(q_terms)
    # radicais da pergunta: "proclamou" e "Proclamação" dividem "procl"
    qroots = {t[:5] for t in q_terms if len(t) >= 4}
    out = []
    for m in _spans(sentence, qtype):
        span = m.group(0).strip(" ,.;:")
        span = re.sub(r"^(?:em|in|de)\s+", "", span, flags=re.I)
        if not span:
            continue
        st = terms(span)
        if qtype in ("pessoa", "lugar"):
            if not st or set(st) <= qset or len(span) < 2:
                continue                       # é o próprio assunto da pergunta
            if any(t[:5] in qroots for t in st if len(t) >= 4):
                continue                       # "Coreia do Sul" pra "capital da coreia do norte"
            if m.start() == 0 and len(st) == 1:
                continue                       # palavra sozinha no começo da frase ("Neste", "Terra")
        out.append((m.start(), span))
    return out


_STOP_CAPS = {"o", "a", "os", "as", "em", "no", "na", "de", "ele", "ela", "the", "in", "it", "he", "she",
              "um", "uma", "este", "esta", "esse", "essa", "isso", "seu", "sua", "durante", "apesar", "entre",
              "segundo", "como", "com", "para", "por", "após", "apos", "depois", "antes", "this", "his", "her"}


def has_type(sentence, qtype, q_terms):
    return bool(candidates(sentence, qtype, q_terms)) if qtype else True


def extract_answer(sentence, qtype, q_terms):
    """O trecho do tipo pedido mais perto das palavras da pergunta (ou None)."""
    cands = candidates(sentence, qtype, q_terms)
    if not cands:
        return None
    norm = normalize(sentence)
    anchors = [m.start() for t in set(q_terms) if len(t) > 2 for m in re.finditer(re.escape(t), norm)]
    if not anchors:
        return cands[0][1]
    return min(cands, key=lambda c: min(abs(c[0] - a) for a in anchors))[1]


_QWORDS = {"quem", "qual", "quai", "quando", "onde", "quanto", "quanta", "quantos", "quantas", "como",
           "who", "whom", "when", "where", "what", "which", "how", "many", "much", "foi", "fo", "era",
           "the", "wa", "was", "is", "did", "do", "doe", "que", "o", "a", "os", "as", "de", "do", "da",
           "no", "na", "em", "um", "uma", "in", "of", "on"}


def best_answer(alts, qtype, q_terms):
    """Entre as melhores frases da busca (não só a 1ª), escolhe o trecho do tipo pedido que fica
    mais perto do VERBO/relação da pergunta. → (trecho, frase) ou None.
    alts: [(frase, nota, título do documento)].
    Ex.: "quem fundou a microsoft?" — "microsoft" é o assunto (está no título); "fund" é a relação.
    A frase "Fundada em 1975 por Bill Gates e Paul Allen" tem a relação → ganha da definição."""
    keys = [t for t in dict.fromkeys(q_terms) if len(t) > 2 and t not in _QWORDS]
    title_terms = set()
    for alt in alts:
        if len(alt) > 2:
            title_terms.update(terms(alt[2]))
    rel = [k for k in keys if k not in title_terms]
    best, best_v = None, 0.0
    for rank, alt in enumerate(alts):
        sent, score = alt[0], alt[1]
        cands = candidates(sent, qtype, q_terms)
        if not cands:
            continue
        norm = normalize(sent)
        st = set(terms(sent))

        def has(k):
            return k in st or k[:5] in norm
        cover = sum(1 for k in keys if has(k)) / (len(keys) or 1)
        anchor_keys = [k for k in rel if has(k)] or [k for k in keys if has(k)]
        anchors = [m.start() for k in anchor_keys
                   for m in re.finditer(re.escape(k[:5] if len(k) > 5 else k), norm)]
        def quality(c):
            span = c[1]
            q = 1.0
            if qtype == "pessoa" and len(terms(span)) < 2:
                q *= 0.6                         # "Estado", "Brasil": nome de pessoa costuma ter 2+ palavras
            return q
        if anchors:
            pos, span = min(cands, key=lambda c: min(abs(c[0] - a) for a in anchors) / quality(c))
            dist = min(abs(pos - a) for a in anchors)
        else:
            pos, span = cands[0]
            dist = 120
        v = score * (0.4 + cover) / (1 + dist / 60) * (1 - 0.04 * rank) * quality((pos, span))
        if rel and not any(has(k) for k in rel):
            v *= 0.35                            # frase não tem a relação pedida (fundou, começou...)
        if v > best_v:
            best, best_v = (span, sent), v
    return best
