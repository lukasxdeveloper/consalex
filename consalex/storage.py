"""Salvar/carregar JSON (com gzip opcional) e arquivos binários compactos, de forma atômica.

Dieta de RAM:
  - save_json escreve em pedaços (não monta uma string gigante de 100+ MB na memória).
  - save_bin/load_bin guardam arrays de inteiros/bytes crus (gzip, em blocos de 8 MB):
    sem base64, sem JSON e sem cópia gigante intermediária.
"""
import array
import gzip
import json
import os
import struct
from pathlib import Path

_MAGIC = b"CXB1"


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    enc = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", compresslevel=4)) if path.suffix == ".gz" \
        else (lambda p: open(p, "w", encoding="utf-8"))
    with opener(tmp) as f:
        for chunk in enc.iterencode(obj):
            f.write(chunk)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


_CHUNK = 8 << 20      # lê/escreve em blocos de 8 MB (sem cópia gigante na memória)


def save_bin(path, meta, arrays):
    """meta: dict JSON pequeno; arrays: {nome: array.array}. Formato (dentro de um gzip):
    'CXB1' + u32 tamanho do cabeçalho + cabeçalho JSON + bytes crus de cada array, em ordem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    header = {"meta": meta, "arrays": [[n, a.typecode, len(a)] for n, a in arrays.items()]}
    hb = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        f.write(_MAGIC + struct.pack("<I", len(hb)) + hb)
        for a in arrays.values():
            mv = memoryview(a).cast("B")
            for i in range(0, len(mv), _CHUNK):
                f.write(mv[i:i + _CHUNK])
            mv.release()
    os.replace(tmp, path)


def load_bin(path):
    """→ (meta, {nome: array.array}). O arquivo é fechado no fim (o Windows deixa retreinar)."""
    with open(path, "rb") as raw:
        gz = raw.read(2) == b"\x1f\x8b"
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        if f.read(4) != _MAGIC:
            raise ValueError(f"{path}: formato desconhecido")
        (n,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(n).decode("utf-8"))
        out = {}
        for name, tc, count in header["arrays"]:
            a = array.array(tc)
            left = count * a.itemsize
            while left:
                block = f.read(min(_CHUNK, left))
                if not block:
                    raise ValueError(f"{path}: arquivo truncado")
                a.frombytes(block)
                left -= len(block)
            out[name] = a
    return header["meta"], out
