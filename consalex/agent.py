"""Agente do ConsAlex: o Decisor (Sistema 1, estilo Jev) escolhe, as ferramentas executam.

Fluxo de cada mensagem:
  1. Decisor responde duas perguntas tipadas:
       intencao → conversa | pergunta | calcular | data_hora | comparar | resumir | aprender | memoria | abrir
       reacao   → neutro | reclamacao | elogio   (sobre a última resposta)
  2. Se a confiança passa do limiar, o agente chama a ferramenta certa; senão usa o cérebro
     normal (busca + diálogo + memória). Cada passo fica registrado em "passos".
  3. Algumas decisões viram AÇÕES pro app executar (baixar da Wikipedia, votar 👍/👎).

Ferramentas (todas locais; só "aprender" usa internet, e só quando você pede):
  calcular   expressão matemática por extenso ou com símbolos, avaliada com segurança (AST)
  data_hora  hora, data, dia da semana, quantos dias faltam pra uma data/Natal/Ano Novo
  comparar   busca os dois assuntos e mostra lado a lado + o que têm em comum
  resumir    acha o documento do assunto e faz um resumo extrativo (frases centrais)
  aprender   pede pro app baixar o artigo da Wikipedia e treinar
  memoria    o que você me contou
  abrir      acha um atalho no Menu Iniciar / Área de Trabalho e abre, ou admite que não achou
"""
import ast
import datetime
import math
import operator
import os
import re
from pathlib import Path

from .facts import RELATION_LABEL, FactBase
from .qa import best_answer, extract_answer, question_type
from .summary import central_sentences
from .text import normalize, terms

_PRONOUNS = {"ele", "ela", "eles", "elas", "isso", "isto", "he", "she", "it", "they"}
TOOL_MIN = 0.65          # confiança mínima pra usar uma ferramenta
REACTION_MIN = 0.80      # confiança mínima pra tratar a mensagem como 👍/👎

WEEKDAYS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
MONTHS = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
          "outubro", "novembro", "dezembro"]


# ------------------------------------------------------------ calculadora ---

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 1000 or abs(a) > 1e6):
            raise ValueError("número grande demais")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" \
            and len(node.args) == 1:
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("expressão não suportada")


_WORD_OPS = [
    (r"\bmultiplicado por\b|\bvezes\b|\btimes\b|(?<=\d)\s*[x×]\s*(?=\d)", " * "),
    (r"\bdividido por\b|\bdivided by\b|÷", " / "),
    (r"\bmais\b|\bplus\b", " + "),
    (r"\bmenos\b|\bminus\b", " - "),
    (r"\belevado (?:a|ao|à)\b|\^", " ** "),
    (r"\bao quadrado\b|\bsquared\b", " ** 2"),
    (r"\bao cubo\b|\bcubed\b", " ** 3"),
]


def extract_math(text):
    s = text.lower().replace("?", " ")
    s = re.sub(r"(\d)\.(\d{3})(?!\d)", r"\1\2", s)          # 1.234 → 1234 (milhar)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)                    # 3,5 → 3.5 (decimal)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|por cento|porcento|percent)\s*(?:de|of)\s*(\d+(?:\.\d+)?)",
               r"(\1/100*\2)", s)
    s = re.sub(r"raiz(?: quadrada)? de\s*(\d+(?:\.\d+)?)|square root of\s*(\d+(?:\.\d+)?)",
               lambda m: f"sqrt({m.group(1) or m.group(2)})", s)
    for pat, rep in _WORD_OPS:
        s = re.sub(pat, rep, s)
    candidates = re.findall(r"[\d.\s+\-*/()%sqrt]+", s)
    candidates = [c.strip() for c in candidates if re.search(r"\d", c) and len(c.strip()) > 0]
    if not candidates:
        return None
    expr = max(candidates, key=len)
    expr = re.sub(r"^[+*/%\s]+|[+\-*/%\s]+$", "", expr)
    return expr or None


def calculate(text):
    expr = extract_math(text)
    if not expr:
        return None
    value = _eval(ast.parse(expr, mode="eval"))
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    shown = f"{value:,.6g}" if isinstance(value, float) else f"{value:,}"
    shown = shown.replace(",", "X").replace(".", ",").replace("X", ".")
    pretty = expr.replace("**", "^").replace("*", "×").replace("/", "÷").replace("sqrt", "√")
    pretty = re.sub(r"\s*([×÷+\-])\s*", r" \1 ", pretty)
    pretty = re.sub(r"\s*\^\s*", "^", re.sub(r"\s+", " ", pretty)).strip()
    return pretty, shown


# ------------------------------------------------------------ data e hora ---

def _parse_target(text, today):
    t = normalize(text)
    if "natal" in t or "christmas" in t:
        target = datetime.date(today.year, 12, 25)
    elif "ano novo" in t or "new year" in t or "reveillon" in t:
        target = datetime.date(today.year + 1, 1, 1)
    else:
        m = re.search(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", t)
        if not m:
            return None
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        year = (int(y) + 2000 if len(y) == 2 else int(y)) if y else today.year
        target = datetime.date(year, mo, d)
    if target < today:
        target = target.replace(year=target.year + 1)
    return target


def date_answer(text, now=None):
    now = now or datetime.datetime.now()
    today = now.date()
    t = normalize(text)
    if re.search(r"\b(quantos dias|falta|faltam|ate|until|how many days)\b", t):
        target = _parse_target(text, today)
        if target:
            days = (target - today).days
            return (f"Faltam {days} dia{'s' if days != 1 else ''} até {target.day:02d}/{target.month:02d}/"
                    f"{target.year} ({WEEKDAYS[target.weekday()]}).")
    if re.search(r"\b(hora|horas|time)\b", t):
        return f"Agora são {now:%H:%M}."
    offset, label = 0, "Hoje"
    if "amanha" in t or "tomorrow" in t:
        offset, label = 1, "Amanhã"
    elif "ontem" in t or "yesterday" in t:
        offset, label = -1, "Ontem"
    day = today + datetime.timedelta(days=offset)
    if re.search(r"\b(ano|year)\b", t) and "dia" not in t:
        return f"Estamos em {today.year}."
    if re.search(r"\b(mes|month)\b", t) and "dia" not in t:
        return f"Estamos em {MONTHS[today.month - 1]} de {today.year}."
    verb = "é" if offset == 0 else ("vai ser" if offset > 0 else "foi")
    return f"{label} {verb} {WEEKDAYS[day.weekday()]}, {day.day} de {MONTHS[day.month - 1]} de {day.year}."


# ---------------------------------------------------------- extração de assunto ---

_FILLER = r"^(?:o|a|os|as|um|uma|the|sobre|de|do|da|dos|das|about|o artigo sobre|o texto sobre|pra mim)\s+"


def _clean(entity):
    e = entity.strip(" ?!.,;:\"'")
    for _ in range(3):
        e = re.sub(_FILLER, "", e, flags=re.I).strip()
    return e


def extract_pair(text):
    t = text.strip().rstrip("?!. ")
    pats = [r"diferen[cç]as? (?:entre|de) (.+?) (?:e|and) (.+)$",
            r"semelhan[cç]as? entre (.+?) e (.+)$",
            r"difference between (.+?) and (.+)$",
            r"compar[ae]r?\s+(.+?)\s+(?:e|com|and|with|to)\s+(.+)$",
            r"(?:melhor,?\s+)?(.+?)\s+(?:vs\.?|versus|ou|or)\s+(.+?)(?:,.*)?$"]
    for p in pats:
        m = re.search(p, t, flags=re.I)
        if m:
            a, b = _clean(m.group(1)), _clean(m.group(2))
            a = re.sub(r"^(?:qual (?:é|e) melhor,?|o que tem de diferente entre)\s*", "", a, flags=re.I)
            if a and b:
                return a, b
    return None


def extract_topic(text):
    t = text.strip().rstrip("?!. ")
    m = re.search(r"\b(?:sobre|about|de|do|da|of)\s+(.+)$", t, flags=re.I)
    topic = m.group(1) if m else re.sub(r"^\S+\s+", "", t)       # tira o verbo ("resume X")
    topic = re.sub(r"\s+(?:na|no|da|on|from)\s+wikip[eé]dia.*$", "", topic, flags=re.I)
    return _clean(topic)



_OPEN_RE = re.compile(
    r"^\s*(?:abrir|abre|open)\s+(?:o|a|os|as|the|app|aplicativo|programa)?\s*(.+)$",
    re.I,
)
_HARD_URGE_RE = re.compile(
    r"^\s*(vai\s*logo(?:\s+porra)?|anda(?:\s+logo)?|cad[eê]|despacha|r[aá]pido(?:\s+a[ií]?)?)\s*[!?.]*\s*$",
    re.I,
)
_SOFT_URGE_RE = re.compile(r"^\s*e\s+a[ií]\s*[!?]*\s*$", re.I)


_SUMMARIZE_RE = re.compile(
    r"\b(?:fala tudo|me conta tudo|conta tudo|resume|resumir|faz um resumo|faça um resumo|summarize)\b",
    re.I,
)


# "abre o arquivo notas.txt" / "abre o readme.md" é arquivo, não aplicativo
_FILE_RE = re.compile(r"\b(?:arquivo|file|documento|txt|readme)\b|\.(?:txt|md|html?|dlg|csv|json)\b", re.I)


def extract_app_name(text):
    """'abrir grok bot' / 'abre o Discord' → 'grok bot'. None se não for um pedido de abrir app."""
    t = text.strip().rstrip("!?.,")
    m = _OPEN_RE.match(t)
    if not m:
        return None
    name = m.group(1).strip()
    name = re.sub(r"^(?:o|a|os|as|the|app|aplicativo|programa)\s+", "", name, flags=re.I)
    name = re.sub(r"\s+(?:pra mim|por favor|please)$", "", name, flags=re.I).strip()
    return name or None


def is_urge(text, hard_only=False):
    t = (text or "").strip()
    if _HARD_URGE_RE.match(t):
        return True
    return False if hard_only else bool(_SOFT_URGE_RE.match(t))


def _norm_app(s):
    s = re.sub(r"[^a-z0-9]+", " ", (s or "").lower())
    return " ".join(s.split())


def start_menu_roots():
    if os.name != "nt":
        return []
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path.home() / "Desktop",
        Path(os.environ.get("PUBLIC") or Path.home().parent / "Public") / "Desktop",
    ]
    return [r for r in roots if r.is_dir()]


def find_start_menu_app(name, roots=None):
    """Acha o atalho do Menu Iniciar / Área de Trabalho cujo nome mais combina. Não executa."""
    needle = _norm_app(name)
    if not needle:
        return None
    compact = needle.replace(" ", "")
    roots = list(roots) if roots is not None else start_menu_roots()
    best, best_score = None, 0.0
    for root in roots:
        try:
            it = root.rglob("*")
        except OSError:
            continue
        for p in it:
            if not p.is_file() or p.suffix.lower() not in {".lnk", ".appref-ms", ".url", ".exe"}:
                continue
            stem = _norm_app(p.stem)
            if not stem:
                continue
            sc = 0.0
            if stem == needle or stem.replace(" ", "") == compact:
                sc = 1.0
            elif needle in stem or compact in stem.replace(" ", ""):
                sc = 0.85 if stem.startswith(needle) or stem.replace(" ", "").startswith(compact) else 0.7
            elif stem in needle:
                sc = 0.6
            else:
                tw, sw = set(needle.split()), set(stem.split())
                if tw and tw <= sw:
                    sc = 0.75
                elif tw and sw and len(tw & sw) / len(tw | sw) >= 0.5:
                    sc = 0.55
            if sc > best_score:
                best, best_score = p, sc
    return best if best_score >= 0.55 else None


def open_start_menu_app(name, roots=None, launch=True):
    """Encontra e, se launch=True, abre o atalho com os.startfile. Devolve (path ou None, mensagem)."""
    found = find_start_menu_app(name, roots=roots)
    if not found:
        return None, f"Não achei “{name}” no Menu Iniciar nem na Área de Trabalho."
    if launch:
        try:
            os.startfile(str(found))  # noqa: S606  # atalho do Menu Iniciar, não um comando livre
        except OSError as e:
            return found, f"Achei {found.stem}, mas não consegui abrir: {e}"
    return found, f"Beleza, abri o {found.stem}."


def _doc_sent_count(brain, di):
    start = brain._doc_start.get(di)
    if start is None:
        return 0
    n, i = 0, start
    while i < len(brain.sentences) and brain.sentences.d[i] == di:
        n += 1
        i += 1
    return n


def _model_sents(brain, di, limit=800):
    start = brain._doc_start.get(di)
    if start is None:
        return []
    out, i = [], start
    while i < len(brain.sentences) and brain.sentences.d[i] == di and len(out) < limit:
        out.append(brain.sentences.t[i])
        i += 1
    return out


def _loose_ok(s):
    words = s.split()
    if not (6 <= len(words) <= 80) or s.rstrip().endswith(":") or "displaystyle" in s:
        return False
    letters = sum(c.isalpha() for c in s)
    return letters / max(len(s), 1) > 0.55


def _raw_article_sents(brain, doc):
    from .corpus import parse_knowledge
    src = doc.get("source") or ""
    root = getattr(brain, "corpus_dir", None)
    if not root or not src:
        return []
    path = Path(root) / src
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    docs = parse_knowledge(text, doc.get("title") or path.stem)
    title = (doc.get("title") or "").strip().lower()
    picked = [d for d in docs if d["title"].strip().lower() == title] or docs
    return [s for d in picked for para in d["paragraphs"] for s in para if _loose_ok(s)]


def _same_topic_docs(brain, best_di, q_terms, min_overlap=0.4):
    best_tt = set(brain._title_terms[best_di])
    q = set(q_terms)
    cands = []
    for di, tt in enumerate(brain._title_terms):
        if not tt:
            continue
        st = set(tt)
        j_title = len(best_tt & st) / len(best_tt | st)
        j_q = (len(q & st) / len(q | st)) if q else 0.0
        if j_title >= 0.5 or (j_q >= min_overlap and (best_tt <= st or st <= best_tt)):
            cands.append((j_title, j_q, _doc_sent_count(brain, di), di))
    cands.sort(key=lambda x: (-x[0], -x[1], -x[2]))
    return cands


def _pick_summary(sents, idf, k=5):
    if not sents:
        return []
    central = central_sentences("\n\n".join(sents), idf, k=max(12, k * 2))
    summary = [sents[0]]
    def distinct(c):
        ct = set(terms(c))
        return all(len(ct & set(terms(x))) / max(1, len(ct | set(terms(x)))) < 0.5 for x in summary)
    for c in central:
        if distinct(c):
            summary.append(c)
        if len(summary) >= k:
            break
    if len(summary) < k:
        for s in sents[1:]:
            if len(s.split()) < 6:
                continue
            if distinct(s):
                summary.append(s)
            if len(summary) >= k:
                break
    return summary[:k]


# ------------------------------------------------------------------ agente ---


class Agent:
    """Ferramentas permitidas = só as de TOOLS (lista fechada, montada no fim da classe)."""

    def __init__(self, brain, log_path=None):
        self.brain = brain
        self.log_path = log_path
        self.launch_apps = True

    def log(self, entry):
        """Uma linha JSON por ação do agente em data/agente.log (auditoria)."""
        if not self.log_path:
            return
        import json
        import time
        entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def decide(self, text):
        d = self.brain.decisor
        if d is None:
            return None, None
        return d.decide(text, "intencao"), d.decide(text, "reacao")

    def run(self, text, history=(), _from_urge=False):
        """Corrige a digitação (se precisar) e executa. A correção vai em r["correcao"]."""
        fixed, changes = self.brain.spell(text) if self.brain.ready else (text, [])
        r = self._run(fixed if changes else text, history, _from_urge)
        if changes:
            r["correcao"] = fixed
            r.setdefault("agent", {}).setdefault("passos", []).insert(
                0, "corrigir digitação: " + ", ".join(f"{a} → {b}" for a, b in changes))
        ag = r.get("agent") or {}
        self.log({"mensagem": text, "intencao": ag.get("intencao"), "confianca": ag.get("confianca"),
                  "ferramenta": ag.get("ferramenta"), "passos": ag.get("passos", []),
                  "acao": (r.get("action") or {}).get("type"), "fonte": r.get("source")})
        return r

    def _run(self, text, history=(), _from_urge=False):
        history = list(history)
        steps = []

        # "vai logo" / "cadê" / "anda": retoma o último pedido de verdade, não vira papo.
        # "e aí?" só retoma se já tem pedido pendente; senão continua como saudação.
        if not _from_urge and is_urge(text):
            prev = next((m["text"] for m in reversed(history)
                         if m.get("role") == "user" and not is_urge(m.get("text") or "")), None)
            if prev:
                steps.append(f"impaciência: retomar “{prev}”")
                out = self.run(prev, history, _from_urge=True)
                out.setdefault("agent", {})
                out["agent"]["passos"] = steps + list((out.get("agent") or {}).get("passos") or [])
                return out
            if is_urge(text, hard_only=True):
                return self._out("Ainda não pediu nada pra eu fazer. Manda o que você quer.",
                                 "agente", {"decisao": "conversa", "confianca": 1.0}, "impaciencia",
                                 steps + ["sem pedido pendente"], confidence=1.0)

        # "abrir X" é ferramenta fechada: nunca cai em busca da Wikipedia
        if extract_app_name(text) and _FILE_RE.search(text):
            dummy = {"decisao": "abrir_arquivo", "confianca": 1.0}
            steps.append("pedido explícito: abrir arquivo")
            return self._tool_abrir_arquivo(text, history, dummy, steps)
        if extract_app_name(text):
            dummy = {"decisao": "abrir", "confianca": 1.0}
            steps.append("pedido explícito: abrir aplicativo")
            return self._tool_abrir(text, history, dummy, steps)

        # "fala tudo sobre X" / "resume X": não depende do decisor acertar
        if _SUMMARIZE_RE.search(text):
            dummy = {"decisao": "resumir", "confianca": 1.0}
            steps.append("pedido explícito: resumir")
            out = self._tool_resumir(text, history, dummy, steps)
            if out is not None:
                return out

        intent, reaction = self.decide(text)
        if intent is None:
            return self.brain.reply(text, history)
        steps.append(f"decidir intenção: {intent['decisao']} ({intent['confianca']:.2f})")
        last_bot = next((i for i in range(len(history) - 1, -1, -1) if history[i].get("role") == "bot"), None)

        # reação à última resposta vira 👍/👎 (o app executa a ação)
        if last_bot is not None and reaction and reaction["confianca"] >= REACTION_MIN \
                and reaction["decisao"] in ("reclamacao", "elogio") and intent["decisao"] == "conversa":
            steps.append(f"decidir reação: {reaction['decisao']} ({reaction['confianca']:.2f})")
            vote = -1 if reaction["decisao"] == "reclamacao" else 1
            text_out = ("Entendi, essa eu errei. Vou anotar e tentar de novo." if vote < 0
                        else "Valeu! Anotei que essa resposta foi boa.")
            return self._out(text_out, "agente", intent, "feedback", steps,
                             action={"type": "vote", "index": last_bot, "value": vote})

        tool = intent["decisao"] if intent["confianca"] >= TOOL_MIN else None
        try:
            handler = self.TOOLS.get(tool)        # lista fechada: nada de getattr com nome livre
            handler = handler.__get__(self) if handler else None
            if handler:
                out = handler(text, history, intent, steps)
                if out is not None:
                    return out
        except Exception as e:                    # ferramenta falhou: cai no cérebro normal
            steps.append(f"ferramenta {tool} falhou: {e}")
        return self._answer(text, history, intent, steps)

    # ------------------------------------------------- perguntas diretas ---
    def _fact_answer(self, text, qtype, history=()):
        """Pergunta direta que a base de fatos sabe responder? → (resposta, fato) ou None."""
        parsed = FactBase.parse_question(text)
        if not parsed:
            return None
        rel, subj = parsed
        if normalize(subj) in _PRONOUNS:
            # "quando ele nasceu?" → "ele" = assunto da última resposta
            last = next((m for m in reversed(list(history)) if m.get("role") == "bot"), {})
            refs = (last.get("meta") or {}).get("refs") or []
            if not refs:
                return None
            subj = refs[0]
        found = self.brain.facts.lookup(subj, rel)
        if not found:
            return None
        s, rel, o, sid = found[0]
        if rel in ("nasceu_em", "morreu_em") and qtype:
            o = extract_answer(o, qtype, terms(text)) or o     # "1873 em Minas Gerais" → "1873"/"Minas Gerais"
        return o, (s, rel, o, sid)

    def _answer(self, text, history, intent, steps):
        b = self.brain
        qtype = question_type(text)
        fa = self._fact_answer(text, qtype, history) if intent["decisao"] in ("pergunta", "conversa", "memoria") \
            else None
        if fa:
            ans, (s, rel, o, sid) = fa
            frase, title = b.sentences.t[sid], b.docs[b.sentences.d[sid]]["title"]
            steps.append(f"base de fatos: ({s}, {RELATION_LABEL.get(rel, rel)}, {o})")
            r = self._out(ans[:1].upper() + ans[1:] + ".", "fatos", intent, "fatos", steps, refs=[title],
                          confidence=0.9)
            r["frase"] = frase
            return r
        r = b.reply(text, history)
        steps.append("responder com busca/diálogo")
        if qtype and r.get("source") == "conhecimento" and r.get("frase") and r.get("confidence", 0) >= 0.5:
            picked = best_answer(r.get("alts") or [(r["frase"], r.get("confidence", 1.0))], qtype, terms(text))
            if picked:
                ans, frase = picked
                steps.append(f"resposta curta ({qtype}): {ans}")
                r["frase"], r["text"] = frase, ans[:1].upper() + ans[1:] + "."
        if r.get("frase") == r.get("text"):
            r.pop("frase", None)
        r["agent"] = {"intencao": intent["decisao"], "confianca": intent["confianca"],
                      "ferramenta": "cerebro" if len(steps) and "resposta curta" not in steps[-1] else "resposta_curta",
                      "passos": steps}
        return r

    @staticmethod
    def _out(text, source, intent, tool, steps, refs=(), action=None, confidence=None):
        r = {"text": text, "source": source, "refs": list(refs), "lang": "pt", "top": [],
             "confidence": confidence if confidence is not None else intent["confianca"],
             "agent": {"intencao": intent["decisao"], "confianca": intent["confianca"],
                       "ferramenta": tool, "passos": steps}}
        if action:
            r["action"] = action
        return r

    # ---------------------------------------------------------- ferramentas ---
    def _tool_calcular(self, text, history, intent, steps):
        res = calculate(text)
        if not res:
            steps.append("calcular: não achei uma conta na frase")
            return None
        expr, value = res
        steps.append(f"calcular: {expr}")
        return self._out(f"{expr} = {value}", "calculadora", intent, "calcular", steps, confidence=1.0)

    def _tool_data_hora(self, text, history, intent, steps):
        steps.append("consultar relógio do sistema")
        return self._out(date_answer(text), "relogio", intent, "data_hora", steps, confidence=1.0)

    def _tool_comparar(self, text, history, intent, steps):
        pair = extract_pair(text)
        if not pair:
            steps.append("comparar: não achei os dois assuntos")
            return None
        lines, refs, found = [], [], []
        for ent in pair:
            steps.append(f"buscar: {ent}")
            r = self.brain.reply(f"o que é {ent}?", [])
            facts = [f for f in self.brain.facts.lookup(ent, k=6) if f[1] != "é"][:3]
            extra = "; ".join(f"{RELATION_LABEL.get(f[1], f[1])} {f[2]}" for f in facts)
            if facts:
                steps.append(f"fatos de {ent}: {len(facts)}")
            if r["source"] == "conhecimento" and r["confidence"] >= 0.5:
                lines.append(f"• {ent.capitalize()}: {r['text']}" + (f" ({extra})" if extra else ""))
                refs += r["refs"]
                found.append(set(t for t in terms(r["text"]) if self.brain.idf.get(t, 0) > self.brain._weak_idf))
            else:
                lines.append(f"• {ent.capitalize()}: ainda não li o suficiente sobre isso.")
        text_out = f"Comparando {pair[0]} e {pair[1]}:\n" + "\n".join(lines)
        if len(found) == 2:
            common = sorted(found[0] & found[1] - set(terms(" ".join(pair))))[:5]
            if common:
                text_out += f"\nEm comum nos textos: {', '.join(common)}."
        return self._out(text_out, "agente", intent, "comparar", steps, refs=refs)

    def _tool_resumir(self, text, history, intent, steps):
        topic = extract_topic(text)
        b = self.brain
        q = terms(topic)
        if not q:
            return None
        lang = b.lid.predict(text)[0]
        ranked = []
        for di, tt in enumerate(b._title_terms):
            if not tt:
                continue
            overlap = len(set(q) & set(tt)) / len(set(q) | set(tt))
            if overlap < 0.25:
                continue
            score = overlap + (0.05 if b.docs[di]["lang"] == lang else 0) \
                - (0.03 if "/importados/" in b.docs[di]["source"] else 0)
            ranked.append((score, _doc_sent_count(b, di), di))
        if not ranked:
            steps.append(f"resumir: não achei documento sobre '{topic}'")
            return None
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # empate de overlap: fica com o artigo mais completo (wiki do Senna, não o snippet de brasil.txt)
        top_score = ranked[0][0]
        close = [r for r in ranked if r[0] >= top_score - 0.05]
        best = max(close, key=lambda r: r[1])[2]
        if ranked[0][0] < 0.3 and _doc_sent_count(b, best) < 3:
            steps.append(f"resumir: não achei documento sobre '{topic}'")
            return None
        title = b.docs[best]["title"]
        steps.append(f"achar documento: {title}")
        sents, refs, seen = [], [], set()
        for _jt, _jq, _n, di in _same_topic_docs(b, best, q):
            for s in _model_sents(b, di):
                key = s.strip().lower()
                if key not in seen:
                    seen.add(key)
                    sents.append(s)
            refs.append(b.docs[di]["title"])
            if len(sents) >= 80:
                break
        if len(sents) < 8:
            raw = _raw_article_sents(b, b.docs[best])
            steps.append(f"ler texto original: {len(raw)} frases")
            for s in raw:
                key = s.strip().lower()
                if key not in seen:
                    seen.add(key)
                    sents.append(s)
        summary = _pick_summary(sents, b.idf, k=5)
        if not summary:
            return None
        steps.append(f"resumo extrativo: {len(summary)} frases de {len(sents)}")
        uniq_refs = list(dict.fromkeys(refs or [title]))
        return self._out(f"Resumo de {title}: " + " ".join(summary), "agente", intent, "resumir", steps,
                         refs=uniq_refs)


    def _tool_abrir(self, text, history, intent, steps):
        name = extract_app_name(text)
        if not name:
            steps.append("abrir: não achei o nome do aplicativo")
            return self._out("Me diz o que abrir, tipo “abrir Discord”.", "agente", intent, "abrir",
                             steps, confidence=1.0)
        steps.append(f"procurar no Menu Iniciar: {name}")
        path, msg = open_start_menu_app(name, launch=self.launch_apps)
        if path is None:
            steps.append("não encontrado")
            return self._out(msg, "agente", intent, "abrir", steps, confidence=1.0)
        steps.append(f"abrir atalho: {path}")
        return self._out(msg, "agente", intent, "abrir", steps, refs=[path.stem], confidence=1.0,
                         action={"type": "open_app", "path": str(path), "name": path.stem})

    def _tool_aprender(self, text, history, intent, steps):
        topic = extract_topic(text)
        if not topic:
            return None
        lang = "en" if self.brain.lid.predict(text)[0] == "en" else "pt"
        steps.append(f"pedir artigo da Wikipedia: {topic} ({lang})")
        return self._out(f"Beleza! Vou ler sobre {topic} na Wikipedia e treinar. Já te conto o que aprendi.",
                         "agente", intent, "aprender", steps,
                         action={"type": "wiki", "title": topic, "lang": lang})

    def _tool_abrir_arquivo(self, text, history, intent, steps):
        """Abre um arquivo de texto do usuário (só leitura). Nome na frase → procura nas pastas
        do usuário; sem nome → o app abre o seletor de arquivos (o cursor clica no 📎)."""
        path, why = find_user_file(text)
        if path:
            steps.append(f"achar arquivo: {path}")
            return self._out(f"Achei {path.name}. Vou abrir e ler.", "agente", intent, "abrir_arquivo", steps,
                             action={"type": "open_file", "path": str(path)})
        steps.append(f"arquivo: {why}")
        return self._out("Beleza, escolhe o arquivo que eu leio." if why == "sem nome" else
                         f"Não achei esse arquivo ({why}). Escolhe ele aqui que eu leio.",
                         "agente", intent, "abrir_arquivo", steps, action={"type": "pick_file"})

    def _tool_memoria(self, text, history, intent, steps):
        r = self.brain.reply(text, history)
        if r["source"] == "memoria":
            steps.append("buscar na memória: achei")
            r["agent"] = {"intencao": intent["decisao"], "confianca": intent["confianca"],
                          "ferramenta": "memoria", "passos": steps}
            return r
        mem = self.brain.memory
        items = mem.statements()[-5:] if mem else []
        steps.append(f"listar memória: {len(items)} itens")
        if not items:
            return self._out("Ainda não sei nada sobre você. Me conta alguma coisa!", "memoria", intent,
                             "memoria", steps)
        return self._out("O que eu lembro do que você me contou:\n" + "\n".join(f"• {s}" for s in items),
                         "memoria", intent, "memoria", steps, refs=["memória"])


Agent.TOOLS = {                                   # lista FECHADA de ferramentas do agente
    "calcular": Agent._tool_calcular,
    "data_hora": Agent._tool_data_hora,
    "comparar": Agent._tool_comparar,
    "resumir": Agent._tool_resumir,
    "aprender": Agent._tool_aprender,
    "memoria": Agent._tool_memoria,
    "abrir_arquivo": Agent._tool_abrir_arquivo,
    "abrir": Agent._tool_abrir,
}


# ------------------------------------------------------------ arquivos do usuário ---

def user_folders():
    from pathlib import Path
    home = Path.home()
    return [p for p in (home / "Desktop", home / "Documents", home / "Downloads",
                        home / "OneDrive" / "Desktop", home / "OneDrive" / "Documents") if p.is_dir()]


def find_user_file(text, max_depth=2):
    """Acha o arquivo citado na frase (só tipos de texto suportados, só nas pastas do usuário).
    Retorna (Path, None) ou (None, motivo)."""
    from pathlib import Path
    from .importer import MAX_BYTES, SUPPORTED
    exts = "|".join(e.lstrip(".") for e in SUPPORTED)
    m = re.search(r'["“]([^"”]+\.(?:' + exts + r'))["”]'          # "meu arquivo.txt" (com espaço, entre aspas)
                  r'|([A-Za-z]:\\[^:*?"<>|\n]+?\.(?:' + exts + r'))\b'   # caminho completo C:\...
                  r'|([\w\-.]+\.(?:' + exts + r'))\b', text, flags=re.I)   # nome simples
    if not m:
        return None, "sem nome"
    name = next(g for g in m.groups() if g).strip(" \"'")
    allowed = [f.resolve() for f in user_folders()] + [Path.home().resolve()]
    cand = Path(name)
    hits = []
    if cand.is_absolute():
        hits = [cand] if cand.exists() else []
    else:
        base = Path(name).name.lower()
        for folder in user_folders():
            for p in [folder] + [d for d in folder.iterdir() if d.is_dir()][:200]:
                try:
                    hits += [f for f in p.iterdir() if f.is_file() and f.name.lower() == base]
                except OSError:
                    continue
                if max_depth < 2:
                    break
    hits = [h for h in hits if h.suffix.lower() in SUPPORTED]
    hits = [h for h in hits if any(a in h.resolve().parents for a in allowed)]
    if not hits:
        return None, f"não encontrei {name}"
    best = max(hits, key=lambda h: h.stat().st_mtime)
    if best.stat().st_size > MAX_BYTES:
        return None, "arquivo grande demais"
    return best, None
