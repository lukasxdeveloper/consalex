"""Persistência dos chats: um JSON por chat em data/chats/."""
import time
import uuid
from pathlib import Path

from .storage import load_json, save_json


class ChatStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, chat_id):
        return self.folder / f"{chat_id}.json"

    def create(self, title="Novo chat"):
        now = time.time()
        chat = {"id": uuid.uuid4().hex[:12], "title": title, "created": now, "updated": now,
                "messages": [], "knowledge": {}, "sources": {}}
        self.save(chat)
        return chat

    def save(self, chat):
        chat["updated"] = time.time()
        save_json(self._path(chat["id"]), chat)

    def load(self, chat_id):
        return load_json(self._path(chat_id))

    def delete(self, chat_id):
        p = self._path(chat_id)
        if p.exists():
            p.unlink()

    def list(self):
        chats = [load_json(p) for p in self.folder.glob("*.json")]
        chats = [c for c in chats if c]
        return sorted(chats, key=lambda c: c.get("updated", 0), reverse=True)

    @staticmethod
    def add_message(chat, role, text, meta=None):
        msg = {"role": role, "text": text, "ts": time.time(), "meta": meta or {}}
        chat["messages"].append(msg)
        meta = meta or {}
        if role == "bot":
            src = meta.get("source")
            if src:
                chat["sources"][src] = chat["sources"].get(src, 0) + 1
            for ref in meta.get("refs", []):
                chat["knowledge"][ref] = chat["knowledge"].get(ref, 0) + 1
        return msg
