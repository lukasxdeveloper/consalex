"""ConsAlex Multi-Format Ingestor — Text, Markdown, Code, Whole Folders & Images (WinRT Offline OCR + Pillow)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".csv", ".tsv", ".html", ".htm", ".xml",
    ".yaml", ".yml", ".ini", ".cfg", ".log", ".dlg",
    ".py", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".cs", ".js", ".ts", ".tsx",
    ".jsx", ".css", ".scss", ".java", ".kt", ".rs", ".go", ".sql", ".bat", ".ps1", ".sh",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SKIP_DIRS = {
    ".git", ".svn", ".hg", "node_modules", "build", "dist", "out", "target",
    "__pycache__", ".venv", ".venv-build", "venv", ".next", ".cache", ".idea", ".vscode",
}

COLOR_PALETTE = [
    ("Preto", (15, 15, 18)), ("Branco", (245, 245, 245)), ("Cinza", (130, 134, 142)),
    ("Dourado", (235, 175, 35)), ("Âmbar", (225, 130, 20)), ("Amarelo", (240, 220, 60)),
    ("Laranja", (235, 105, 35)), ("Vermelho", (205, 45, 45)), ("Rosa", (225, 105, 165)),
    ("Roxo", (135, 70, 195)), ("Azul Escuro", (22, 48, 92)), ("Azul", (45, 125, 220)),
    ("Ciano", (40, 190, 210)), ("Verde Esmeralda", (25, 165, 115)), ("Verde", (60, 175, 70)),
    ("Marrom", (125, 75, 40)),
]


def _nearest_color_name(rgb: Tuple[int, int, int]) -> str:
    r, g, b = rgb
    best_name, best_d = "Neutro", 1e9
    for name, (cr, cg, cb) in COLOR_PALETTE:
        d = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if d < best_d:
            best_d = d
            best_name = name
    return best_name


def run_winrt_ocr(image_path: str | Path, timeout: int = 25) -> str:
    """Extract text from an image using Windows 11 built-in offline WinRT OcrEngine."""
    if os.name != "nt":
        return ""
    abs_path = str(Path(image_path).resolve()).replace("'", "''")
    ps_script = f"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
[void][Windows.Storage.FileAccessMode, Windows.Storage, ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like "IAsyncOperation*" }})[0]
Function Await($WinRtTask, $ResultType) {{
  $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
  $netTask = $asTask.Invoke($null, @($WinRtTask))
  $netTask.Wait(-1) | Out-Null
  return $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{abs_path}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {{
  $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
  if ($langs.Count -gt 0) {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0]) }}
}}
if ($null -ne $engine) {{
  $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  Write-Output $res.Text
}}
$stream.Dispose()
"""
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (proc.stdout or "").strip()
    except Exception:
        return ""


def analyze_image(image_path: str | Path, thumbs_dir: Path) -> Dict[str, Any]:
    """Extract dimensions, dominant colors, brightness, and save a compact JPEG thumbnail."""
    p = Path(image_path)
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(p) as im:
        fmt = im.format or p.suffix.lstrip(".").upper()
        w, h = im.size
        rgb = im.convert("RGB")
        # Dominant colors via quantized palette on downscaled image
        small = rgb.resize((64, 64))
        pal = small.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
        palette_raw = pal.getpalette() or []
        counts = sorted(pal.getcolors() or [], reverse=True)[:5]
        colors = []
        for cnt, idx in counts:
            base = idx * 3
            if base + 2 < len(palette_raw):
                cr, cg, cb = palette_raw[base], palette_raw[base + 1], palette_raw[base + 2]
                colors.append({"hex": f"#{cr:02x}{cg:02x}{cb:02x}", "name": _nearest_color_name((cr, cg, cb)), "ratio": round(cnt / (64 * 64), 3)})
        # Mean brightness
        gray = small.convert("L")
        pixels = list(gray.getdata())
        mean_lum = sum(pixels) / max(1, len(pixels))
        tone = "Escura" if mean_lum < 75 else ("Clara" if mean_lum > 180 else "Equilibrada")
        # Thumbnail
        thumb_im = rgb.copy()
        thumb_im.thumbnail((360, 360))
        digest = hashlib.md5(f"{p.name}|{w}x{h}|{time.time()}".encode("utf-8", "ignore")).hexdigest()[:12]
        thumb_path = thumbs_dir / f"img_{digest}.jpg"
        thumb_im.save(thumb_path, format="JPEG", quality=82, optimize=True)
    return {
        "width": w,
        "height": h,
        "aspect": round(w / max(1, h), 2),
        "format": fmt,
        "tone": tone,
        "colors": colors,
        "thumb_path": str(thumb_path),
    }


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def strip_html(html: str) -> str:
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def ingest_image(core, image_path: str | Path, thumbs_dir: Path, caption: str = "", original_name: Optional[str] = None, tags: str = "") -> Dict[str, Any]:
    p = Path(image_path)
    title = (original_name or p.name).strip()
    meta = analyze_image(p, thumbs_dir)
    ocr_text = run_winrt_ocr(p)
    meta["ocr_text"] = ocr_text
    meta["caption"] = caption.strip()
    color_desc = ", ".join(f"{c['name']} ({c['hex']})" for c in meta["colors"][:4])
    parts = [
        f"Imagem analisada: {title} ({meta['width']}x{meta['height']} px, formato {meta['format']}, iluminação {meta['tone']}).",
        f"Cores dominantes: {color_desc}." if color_desc else "",
        f"Descrição/Notas: {caption.strip()}" if caption.strip() else "",
        f"Texto extraído por OCR:\n{ocr_text}" if ocr_text else "Nenhum texto legível detectado por OCR nesta imagem.",
    ]
    body = "\n\n".join(x for x in parts if x)
    res = core.add_node(
        title=title,
        text=body,
        source_type="imagem",
        source_path=str(p),
        tags=(tags + ",imagem,ocr").strip(","),
        metadata=meta,
        thumb_path=meta["thumb_path"],
    )
    res["ocr_chars"] = len(ocr_text)
    res["ocr_preview"] = ocr_text[:200]
    res["dimensions"] = f"{meta['width']}x{meta['height']}"
    return res


def ingest_file(core, file_path: str | Path, thumbs_dir: Path, original_name: Optional[str] = None, tags: str = "", source_type_override: Optional[str] = None) -> Dict[str, Any]:
    p = Path(file_path)
    ext = p.suffix.lower()
    display_name = (original_name or p.name).strip()
    if ext in IMAGE_EXTS:
        return ingest_image(core, p, thumbs_dir, caption="", original_name=display_name, tags=tags)
    if ext not in TEXT_EXTS:
        raise ValueError(f"Formato não suportado: {ext or 'sem extensão'}")
    text = read_text_file(p)
    if ext in (".html", ".htm"):
        text = strip_html(text)
    is_md = ext in (".md", ".markdown")
    stype = source_type_override or ("markdown" if is_md else "texto")
    title = Path(display_name).stem.replace("_", " ").strip() or display_name
    return core.add_node(
        title=title,
        text=text[:60000],
        source_type=stype,
        source_path=str(p),
        tags=(tags + f",{ext.lstrip('.')}").strip(","),
        metadata={"filename": display_name, "ext": ext, "bytes": p.stat().st_size if p.exists() else len(text)},
        is_markdown=is_md,
    )


def ingest_folder(core, folder_path: str | Path, thumbs_dir: Path, max_files: int = 180, tags: str = "") -> Dict[str, Any]:
    root = Path(folder_path).expanduser()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Pasta não encontrada: {folder_path}")
    ingested, skipped, errors = 0, 0, 0
    added_titles: List[str] = []
    total_chunks = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith("backup_") and not d.startswith(".")]
        for fname in filenames:
            if ingested >= max_files:
                break
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if ext not in TEXT_EXTS and ext not in IMAGE_EXTS:
                skipped += 1
                continue
            try:
                if fpath.stat().st_size > 2 * 1024 * 1024:
                    skipped += 1
                    continue
                rel = str(fpath.relative_to(root))
                if ext in IMAGE_EXTS:
                    r = ingest_image(core, fpath, thumbs_dir, caption=f"Pasta: {root.name} ({rel})", original_name=rel, tags=(tags + f",pasta,{root.name}").strip(","))
                else:
                    r = ingest_file(core, fpath, thumbs_dir, original_name=rel, tags=(tags + f",pasta,{root.name}").strip(","), source_type_override="pasta")
                if not r.get("duplicate"):
                    ingested += 1
                    total_chunks += int(r.get("chunks", 0))
                    if len(added_titles) < 15:
                        added_titles.append(r.get("title", rel))
                else:
                    skipped += 1
            except Exception:
                errors += 1
        if ingested >= max_files:
            break
    core.emit("folder_ingested", f"Pasta absorvida: {root.name} ({ingested} arquivos, {total_chunks} blocos)", {"folder": str(root), "ingested": ingested, "skipped": skipped})
    return {"folder": str(root), "ingested": ingested, "skipped": skipped, "errors": errors, "chunks": total_chunks, "sample_titles": added_titles}
