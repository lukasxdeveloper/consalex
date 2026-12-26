"""ConsAlex Auto-Treino — Autonomous Random Wikipedia Article Learner (PT / EN / PT+EN)."""
from __future__ import annotations

import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

HEADERS = {"User-Agent": "ConsAlexNeuralStudio/2.0 (local offline-first AI workbench; educational)"}


def _safe_filename(title: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", (title or "artigo").strip(), flags=re.UNICODE)
    return s.strip("_")[:80] or "artigo"


def fetch_random_wiki_article(lang: str = "pt", timeout: int = 14) -> Optional[Dict[str, str]]:
    """Fetch a batch of random Wikipedia articles in 1 request and pick the richest non-stub one."""
    lang = "en" if lang == "en" else "pt"
    for _ in range(3):
        r = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": 10,
                "prop": "extracts|info",
                "inprop": "url",
                "explaintext": 1,
                "exchars": 6500,
                "format": "json",
            },
            headers=HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            continue
        pages = (r.json().get("query") or {}).get("pages") or {}
        candidates = []
        for _, pdata in pages.items():
            title = (pdata.get("title") or "").strip()
            text = (pdata.get("extract") or "").strip()
            if not title or len(text) < 380:
                continue
            low = text[:300].lower()
            if "pode referir-se a" in low or "may refer to" in low or "(desambiguação)" in title.lower():
                continue
            candidates.append({"title": title, "text": text[:8000], "lang": lang, "url": pdata.get("fullurl") or ""})
        if candidates:
            candidates.sort(key=lambda c: len(c["text"]), reverse=True)
            return random.choice(candidates[:3])
    return None


class AutoTrainer:
    """Background autonomous learner that feeds random articles into NeuralCore."""

    def __init__(self, core, corpus_dir: Path):
        self.core = core
        self.corpus_dir = Path(corpus_dir)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lang_mode = "pt"
        self._interval = 4.0
        self._session_count = 0
        self._last_title = ""
        self._last_error = ""
        self._offline = False

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {"running": self._running, "lang_mode": self._lang_mode, "interval": self._interval, "session_count": self._session_count, "last_title": self._last_title, "last_error": self._last_error, "offline": self._offline}

    def step_once(self, lang_mode: Optional[str] = None) -> Dict[str, Any]:
        mode = lang_mode or self._lang_mode
        lang = random.choice(["pt", "en"]) if mode == "both" else ("en" if mode == "en" else "pt")
        try:
            art = fetch_random_wiki_article(lang=lang)
            if not art:
                return {"ok": False, "error": "Nenhum artigo adequado encontrado nesta tentativa."}
            out_dir = self.corpus_dir / art["lang"] / "autotrain"
            out_dir.mkdir(parents=True, exist_ok=True)
            fpath = out_dir / f"{_safe_filename(art['title'])}.txt"
            try:
                fpath.write_text(art["text"], encoding="utf-8")
            except OSError:
                pass
            res = self.core.add_node(title=art["title"], text=art["text"], source_type="auto_treino", source_path=art.get("url") or str(fpath), lang=art["lang"], tags=f"auto_treino,wikipedia,{art['lang']}", metadata={"url": art.get("url", ""), "provider": "Wikipedia"})
            with self._lock:
                self._offline = False
                self._last_error = ""
                if not res.get("duplicate"):
                    self._session_count += 1
                    self._last_title = art["title"]
            return {"ok": True, "article": art["title"], "lang": art["lang"], "result": res}
        except requests.RequestException:
            with self._lock:
                self._offline = True
                self._last_error = "Sem conexão com a internet (Modo Offline ativo — base local segue 100% funcional)."
            self.core.emit("autotrain_offline", "Auto-Treino pausado: modo offline detectado. A base local continua 100% disponível!", {})
            return {"ok": False, "offline": True, "error": self._last_error}
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return {"ok": False, "error": str(exc)}

    def start(self, lang_mode: str = "pt", interval: float = 4.0) -> Dict[str, Any]:
        with self._lock:
            self._lang_mode = lang_mode if lang_mode in ("pt", "en", "both") else "pt"
            self._interval = max(2.0, min(30.0, float(interval)))
            self._offline = False
            self._last_error = ""
            if self._running:
                return self.status()
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="ConsAlexAutoTrain")
            self._thread.start()
        self.core.emit("autotrain_started", f"Auto-Treino iniciado ({self._lang_mode.upper()}) — absorvendo artigos aleatórios...", {"lang_mode": self._lang_mode})
        return self.status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._running = False
        self.core.emit("autotrain_stopped", "Auto-Treino pausado.", {})
        return self.status()

    def _loop(self):
        while True:
            with self._lock:
                if not self._running:
                    break
                mode = self._lang_mode
                wait_s = self._interval
            out = self.step_once(mode)
            if out.get("offline"):
                with self._lock:
                    self._running = False
                break
            slept = 0.0
            while slept < wait_s:
                with self._lock:
                    if not self._running:
                        return
                time.sleep(0.25)
                slept += 0.25
