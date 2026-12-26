"""Memória de longo prazo: aprende com o que o usuário afirma nos chats.

Só AFIRMAÇÕES SOBRE O USUÁRIO viram lembrança ("meu cachorro se chama Thor", "eu moro em
Orlando"): sujeito em 1ª pessoa e nada de pergunta/pedido ("me fala sobre X", "qual é...").
Cada lembrança é indexada com BM25. Depois o cérebro pode recuperar essa
lembrança quando ela for relevante pra uma pergunta ("qual é o meu nome?").
As lembranças também entram no modelo de n-gramas no próximo treino.
Fica tudo local em data/memoria.json.
"""
import re
import time

from .bm25 import BM25
from .storage import load_json, save_json
from .text import terms


# sujeito em 1ª pessoa: a frase fala de quem está digitando
_FIRST_PERSON = re.compile(
    r"^\s*t[oô]\b|\b(eu|meu|minha|meus|minhas|comigo|sou|estou|tenho|moro|gosto|adoro|odeio|trabalho|"
    r"estudo|nasci|prefiro|curto|me chamo|chamo|i|i'm|im|my|mine|me llamo)\b", re.I)
# pedido, pergunta ou comando — não é algo sobre o usuário
_REQUEST = re.compile(
    r"^\s*(me\s+)?(fala|fale|conta|conte|diz|diga|explica|explique|mostra|mostre|resume|resuma|"
    r"compara|compare|aprende|aprenda|pesquisa|pesquise|busca|procura|calcula|calcule|traduz|"
    r"lista|cria|crie|faz|faça|escreve|escreva|quero saber|sabe|qual|quais|quem|quando|onde|como|"
    r"o que|oque|por que|porque|quanto|quantos|quantas|tell|show|explain|what|who|when|where|why|how|"
    r"which|can you|could you|please)\b", re.I)


def is_statement(text):
    """Afirmação sobre o próprio usuário? ("meu cachorro se chama Thor" sim; "me fala sobre X" não)."""
    t = " ".join(text.split())
    if not t or t.startswith("/") or t.endswith("?") or len(t.split()) < 3:
        return False
    if _REQUEST.search(t):
        return False
    return bool(_FIRST_PERSON.search(t))


class Memory:
    def __init__(self, path):
        self.path = path
        self.items = []
        self.index = BM25()
        for it in load_json(path, []) or []:
            self._add(it)

    def _add(self, item):
        self.items.append(item)
        self.index.add(terms(item["text"]))

    def remember(self, text, chat_id=None):
        text = " ".join(text.split())
        if not is_statement(text) or any(it["text"].lower() == text.lower() for it in self.items):
            return False
        self._add({"text": text, "ts": time.time(), "chat": chat_id})
        save_json(self.path, self.items)
        return True

    def search(self, query_terms, k=5):
        return [(self.items[i], s) for i, s in self.index.search(query_terms, k)]

    def statements(self):
        return [it["text"] for it in self.items]

    def cleanup(self):
        """Remove lembranças que não passam no filtro atual. Retorna quantas saíram."""
        keep = [it for it in self.items if is_statement(it["text"])]
        removed = len(self.items) - len(keep)
        if removed:
            self.items, self.index = [], BM25()
            for it in keep:
                self._add(it)
            save_json(self.path, self.items)
        return removed

    def clear(self):
        self.items = []
        self.index = BM25()
        save_json(self.path, self.items)
