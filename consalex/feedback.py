"""Aprendizado por 👍/👎: cada voto ajusta o peso daquela resposta nas próximas vezes.

O ajuste é por par (pergunta, resposta): o voto vale forte pra perguntas parecidas com a
que você votou e fraco pras outras. Assim um 👎 em "o que é python?" não estraga a mesma
frase quando ela for a resposta certa de outra pergunta.
Fica salvo em data/feedback.json.
"""
from .storage import load_json, save_json
from .text import terms


def _overlap(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


class Feedback:
    def __init__(self, path):
        self.path = path
        self.items = load_json(path, []) or []     # [{"q": termos, "a": texto, "v": +1/-1}]
        self._index()

    def _index(self):
        self._by_answer = {}
        for it in self.items:
            self._by_answer.setdefault(it["a"], []).append(it)

    def vote(self, question, answer, value):
        q = terms(question)
        for it in self.items:
            if it["a"] == answer and it["q"] == q:
                it["v"] = value
                it["pergunta"] = question
                break
        else:
            self.items.append({"q": q, "a": answer, "v": value, "pergunta": question})
        self._index()
        save_json(self.path, self.items)

    def factor(self, q_terms, answer):
        """Multiplicador de score: até ×1.3 com 👍 e até ×0.3 com 👎 (pra perguntas parecidas)."""
        f = 1.0
        for it in self._by_answer.get(answer, ()):
            sim = 0.25 + 0.75 * _overlap(q_terms, it["q"])   # mesma pergunta → peso cheio
            f *= (1 + 0.3 * sim) if it["v"] > 0 else (1 - 0.7 * sim)
        return max(0.1, min(1.5, f))

    def __len__(self):
        return len(self.items)
