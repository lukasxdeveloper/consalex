"""Download opcional de artigos da Wikipedia (só roda quando você pede).

Usa a API pública da Wikipedia (MediaWiki action API, prop=extracts, texto puro);
se falhar, cai pro endpoint REST /api/rest_v1/page/summary (só o resumo).
Nenhum dado seu é enviado: a requisição leva apenas o título do artigo.
O texto é salvo em corpus/<idioma>/wiki/<titulo>.txt — depois é só treinar.
Conteúdo da Wikipedia é CC BY-SA; o arquivo guarda a URL de origem.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "ConsAlex/1.0 (hobby chatbot; offline learning; python-urllib)"
SKIP_SECTIONS = {
    "referencias", "referências", "ligacoes externas", "ligações externas", "ver tambem", "ver também",
    "bibliografia", "notas", "notas e referencias", "notas e referências", "leitura adicional",
    "references", "external links", "see also", "notes", "further reading", "bibliography",
    "sources", "citations",
}
_HEADER_RE = re.compile(r"^(=+)\s*(.*?)\s*=+$")


class RateLimited(Exception):
    pass


ALLOWED_HOST_SUFFIX = ".wikipedia.org"


def check_url(url):
    """Segurança: o ConsAlex só fala com *.wikipedia.org, por HTTPS. Qualquer outra coisa é bloqueada."""
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "").lower()
    if u.scheme != "https" or not (host.endswith(ALLOWED_HOST_SUFFIX) and host.count(".") == 2):
        raise PermissionError(f"bloqueado: o ConsAlex só acessa https://*.wikipedia.org (pediu {host or url})")
    return url


def _get(url, timeout=20, retries=5):
    """GET com retry: em 429/503 espera o Retry-After (ou 5s, 10s, 20s...) e tenta de novo."""
    check_url(url)
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == retries - 1:
                if e.code in (429, 503):
                    raise RateLimited(f"Wikipedia pediu pra esperar (HTTP {e.code})") from e
                raise
            wait = e.headers.get("Retry-After", "")
            time.sleep(min(120, int(wait)) if wait.isdigit() else 5 * 2 ** attempt)


def _check_lang(lang):
    if not re.fullmatch(r"[a-z]{2,3}", lang or ""):
        raise ValueError(f"código de idioma inválido: {lang!r}")


class Truncated(Exception):
    pass


MIN_RATIO = 0.12   # texto puro costuma ter >25% do tamanho do wikitexto; bem menos = veio cortado


def _full_html(title, lang):
    """Página inteira em HTML (REST page/html) → texto. Alternativa ao extracts, nunca o resumo."""
    from .importer import html_to_text
    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
    url = check_url(f"https://{lang}.wikipedia.org/api/rest_v1/page/html/{slug}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", errors="replace")
    _, text = html_to_text(html)
    # o HTML vira "# Seção" nos h2; aqui queremos o formato "== Seção ==" do extracts
    return re.sub(r"(?m)^# (.+)$", r"== \1 ==", text)


def fetch_article(title, lang="pt"):
    """Retorna (titulo_oficial, texto_puro, url) com o artigo COMPLETO.

    1º: action API prop=extracts (texto puro inteiro) + prop=info (tamanho real da página).
    2º: se falhar ou vier curto demais pro tamanho da página: REST page/html (página inteira).
    Nunca cai no /summary (só introdução) — esse era o bug que truncou 22 artigos.
    """
    _check_lang(lang)
    q = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "extracts|info",
                                "explaintext": 1, "redirects": 1, "titles": title})
    text, real, page_len = "", title, 0
    try:
        data = _get(f"https://{lang}.wikipedia.org/w/api.php?{q}")
        page = next(iter(data["query"]["pages"].values()))
        if "missing" in page:
            raise LookupError(f"Artigo não encontrado na Wikipedia ({lang}): {title}")
        real, text, page_len = page.get("title", title), page.get("extract", ""), page.get("length", 0)
    except (LookupError, RateLimited):
        raise
    except Exception:
        text = ""
    if not text or (page_len and len(text) < MIN_RATIO * page_len):
        try:
            text = _full_html(real, lang)
        except Exception as e:
            if not text:
                raise Truncated(f"não consegui o texto completo de '{real}': {e}")
        if page_len and len(text) < MIN_RATIO * page_len:
            raise Truncated(f"'{real}' veio cortado ({len(text)} de ~{page_len} caracteres)")
    url = f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(real.replace(" ", "_"))
    return real, clean(text), url


def short_articles(corpus_dir, min_bytes=2048):
    """Artigos já baixados que parecem truncados (só a introdução)."""
    from pathlib import Path as _P
    out = []
    for p in sorted(_P(corpus_dir).glob("*/wiki/*.txt")):
        if p.stat().st_size < min_bytes:
            head = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"(?m)^# (.+)$", head)
            out.append((p, m.group(1).strip() if m else p.stem.replace("_", " "), p.parent.parent.name))
    return out


# Parênteses com pronúncia/IPA/escritas não latinas: "(ポケモン, pronunciado: [ˈpəʊkəmɒn])"
_NOISY_PAREN = re.compile(r"\s*\((?:[^()]*?(?:[ɐ-ʯͰ-ϿЀ-ӿ֐-ۿ"
                          r"぀-ヿ一-鿿가-힯]|pronuncia|pronounced|IPA|AFI)[^()]*)\)",
                          re.IGNORECASE)


def strip_noise(text):
    return _NOISY_PAREN.sub("", text)


def clean(text):
    text = strip_noise(text)
    out, skipping, skip_level = [], False, 0
    for line in text.splitlines():
        m = _HEADER_RE.match(line.strip())
        if m:
            level, name = len(m.group(1)), m.group(2).strip().lower()
            if skipping and level > skip_level:
                continue
            skipping = name in SKIP_SECTIONS
            skip_level = level
            out.append("")
            continue
        if not skipping:
            out.append(line.strip())
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def safe_name(title):
    s = re.sub(r"[^\w\- ]+", "", title, flags=re.UNICODE).strip().replace(" ", "_")
    return s[:80] or "artigo"


def already_downloaded(title, lang, corpus_dir):
    return (Path(corpus_dir) / lang / "wiki" / f"{safe_name(title)}.txt").exists()


def download(title, lang, corpus_dir):
    real, text, url = fetch_article(title, lang)
    path = Path(corpus_dir) / lang / "wiki" / f"{safe_name(real)}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"// fonte: {url} (Wikipedia, CC BY-SA)\n# {real}\n\n{text}\n", encoding="utf-8")
    return path, real
