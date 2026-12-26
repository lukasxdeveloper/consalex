"""O ConsAlex "comenta" um texto que acabou de aprender.

  - palavras-chave: TF × IDF (IDF do modelo; palavra que o modelo nunca viu ganha IDF máximo)
  - resumo extrativo: as frases mais próximas do centróide TF-IDF do texto
  - palavras novas: termos que não existiam no vocabulário antes do treino
  - uma frase "própria", gerada pelo modelo de trigramas a partir da palavra-chave
"""
import math
from collections import Counter

from .corpus import parse_knowledge
from .text import normalize, stem, surface_tokens, terms
from .vectors import cosine_sparse, tfidf_vector

TEMPLATES = {
    "pt": {"read": "Li \"{title}\": {n} frase{ns}, {new} palavra{ws} que eu não conhecia.",
           "about": "Pelo que entendi, o texto fala de: {kw}.",
           "summary": "Resumindo do meu jeito: {s}",
           "own": "E arrisco uma frase minha sobre isso: {g}"},
    "en": {"read": "I read \"{title}\": {n} sentence{ns}, {new} word{ws} I didn't know.",
           "about": "As far as I can tell, it's about: {kw}.",
           "summary": "My summary: {s}",
           "own": "And here's a sentence of my own about it: {g}"},
}


def _sample(text, limit=1_500_000):
    """Texto enorme: pega pedaços espalhados até `limit` caracteres."""
    if len(text) <= limit:
        return text
    paras = text.split("\n\n")
    step = max(1, int(len(text) / limit) + 1)
    return "\n\n".join(paras[::step])


def keywords(text, idf, k=8, toks=None):
    idf_max = max(idf.values()) if idf else 1.0
    tf = Counter(t for t in (toks if toks is not None else terms(text)) if len(t) > 2 and not t.isdigit())
    scored = {t: (1 + math.log(c)) * idf.get(t, idf_max) for t, c in tf.items()}
    return [t for t, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:k]]


def central_sentences(text, idf, k=2):
    docs = parse_knowledge(text, "")
    sents = [s for d in docs for p in d["paragraphs"] for s in p if 5 <= len(s.split()) <= 60]
    if not sents:
        return []
    if len(sents) > 3000:                       # texto enorme: amostra espalhada pelo texto todo
        step = len(sents) // 3000 + 1
        sents = sents[::step]
    vecs = [tfidf_vector(terms(s), idf) for s in sents]
    centroid = Counter()
    for v in vecs:
        centroid.update(v)
    centroid = tfidf_vector({t: c for t, c in centroid.items()}, {}, 1.0)
    ranked = sorted(range(len(sents)), key=lambda i: -cosine_sparse(vecs[i], centroid))[:k]
    return [sents[i] for i in sorted(ranked)]


def comment(info, old_vocab, brain):
    """info: resultado de importer.import_file. old_vocab: set de termos antes do treino."""
    text, lang = info["text"], info.get("lang", "pt")
    tpl = TEMPLATES.get(lang, TEMPLATES["pt"])
    idf = getattr(brain, "idf", {}) or {}
    toks = terms(text)                          # uma vez só (texto de 15 MB = milhões de palavras)
    new_words = sorted(t for t in set(toks) if t not in old_vocab and len(t) > 2)
    kws = keywords(text, idf, toks=toks)
    text = _sample(text)                        # o resto (resumo, formas escritas) usa amostra
    n, new = info["sentences"], len(new_words)
    lines = [tpl["read"].format(title=info["title"], n=n, new=new, ns="" if n == 1 else "s",
                                ws="" if new == 1 else "s")]
    if kws:
        surface = _surface_for(text, kws)
        lines.append(tpl["about"].format(kw=", ".join(surface[:6])))
    summ = central_sentences(text, idf) if info.get("kind") != "diálogo" else []
    if summ:
        lines.append(tpl["summary"].format(s=" ".join(summ)))
    if brain is not None and getattr(brain, "ready", False) and kws:
        seeds = [w for w in _surface_for(text, kws) if w in brain.ng.bi]
        if seeds:
            lines.append(tpl["own"].format(g=brain.ng.generate(seed=seeds[0], rng=brain.rng)))
    return {"text": "\n".join(lines), "keywords": kws, "new_words": new_words}


def _surface_for(text, stems):
    """Mapeia termos (sem acento, com stem) de volta para a forma escrita mais comum no texto."""
    forms = {}
    for w in surface_tokens(text):
        if w.isalnum():
            forms.setdefault(stem(normalize(w)), Counter())[w] += 1
    return [forms[s].most_common(1)[0][0] if s in forms else s for s in stems]
