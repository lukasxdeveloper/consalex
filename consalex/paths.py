"""Onde ficam corpus/, model/ e data/ — rodando como script ou como .exe (PyInstaller)."""
import shutil
import sys
from pathlib import Path


def app_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent      # ao lado do ConsAlex.exe
    return Path(__file__).resolve().parent.parent


def ensure_layout(root):
    """No .exe, o corpus e o modelo já treinado vêm embutidos; na 1ª execução são copiados
    pra fora (editáveis). Se o .exe estiver na pasta do projeto, usa as pastas que já existem."""
    base = Path(getattr(sys, "_MEIPASS", root))
    for name in ("corpus", "model"):
        dest, bundled = root / name, base / name
        if not dest.exists() and bundled.exists() and bundled != dest:
            shutil.copytree(bundled, dest)
    for sub in ("corpus", "data", "model"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root
