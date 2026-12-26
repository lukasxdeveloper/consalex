"""ConsAlex Neural Studio — Flask Backend serving the J.A.R.V.I.S. 3D Core & Hybrid Intelligence."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from consalex.autotrain import AutoTrainer
from consalex.ingestor import IMAGE_EXTS, ingest_file, ingest_folder, ingest_image
from consalex.neural_core import NeuralCore

# Optional overrides (useful for tests or portable installs); defaults live next to web_app.py.
DATA_DIR = Path(os.environ.get("CONSALEX_DATA_DIR") or ROOT / "data")
CORPUS_DIR = Path(os.environ.get("CONSALEX_CORPUS_DIR") or ROOT / "corpus")
MODEL_DIR = Path(os.environ.get("CONSALEX_MODEL_DIR") or ROOT / "model")
THUMBS_DIR = DATA_DIR / "thumbs"
STATIC_DIR = ROOT / "static"
DATA_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

core = NeuralCore(DATA_DIR / "neural_core.db", corpus_dir=CORPUS_DIR)
auto_trainer = AutoTrainer(core, CORPUS_DIR)

legacy_agent = None
legacy_ready = False


def _load_legacy_brain():
    global legacy_agent, legacy_ready
    try:
        from consalex.agent import Agent
        from consalex.brain import ConsAlex
        from consalex.memory import Memory
        if (MODEL_DIR / "conhecimento.bin").exists():
            mem = Memory(DATA_DIR / "memoria.json")
            brain = ConsAlex(MODEL_DIR, memory=mem, corpus_dir=CORPUS_DIR)
            legacy_agent = Agent(brain)
            legacy_ready = True
            core.emit("system", "Motor clássico ConsAlex (2.150+ artigos + ferramentas) acoplado ao Núcleo Neural.", {})
    except Exception as exc:
        core.emit("system", f"Núcleo Neural ativo em modo standalone ({exc}).", {})


threading.Thread(target=_load_legacy_brain, daemon=True, name="LegacyBrainLoader").start()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health")
def api_health():
    st = core.get_stats()
    return jsonify({
        "ok": True,
        "legacy_ready": legacy_ready,
        "total_nodes": st["total_nodes"],
        "total_edges": st["total_edges"],
        "auto_train": auto_trainer.status(),
    })


@app.route("/api/stats")
def api_stats():
    st = core.get_stats()
    st["auto_train"] = auto_trainer.status()
    st["legacy_ready"] = legacy_ready
    return jsonify(st)


@app.route("/api/core/graph")
def api_core_graph():
    limit = min(240, max(20, int(request.args.get("limit", 150))))
    stype = request.args.get("type", "all")
    q = request.args.get("q", "").strip()
    data = core.get_graph(limit=limit, source_type=stype, query=q)
    data["auto_train"] = auto_trainer.status()
    return jsonify(data)


@app.route("/api/nodes")
def api_nodes():
    stype = request.args.get("type", "all")
    q = request.args.get("q", "").strip()
    limit = min(300, max(10, int(request.args.get("limit", 120))))
    offset = max(0, int(request.args.get("offset", 0)))
    return jsonify(core.list_nodes(source_type=stype, query=q, limit=limit, offset=offset))


@app.route("/api/nodes/<int:node_id>", methods=["GET"])
def api_node_detail(node_id: int):
    detail = core.get_node_detail(node_id)
    if not detail:
        return jsonify({"error": "Nó não encontrado"}), 404
    return jsonify(detail)


@app.route("/api/nodes/<int:node_id>", methods=["DELETE"])
def api_node_delete(node_id: int):
    ok = core.delete_node(node_id)
    if not ok:
        return jsonify({"error": "Nó não encontrado"}), 404
    return jsonify({"ok": True, "id": node_id})


@app.route("/api/nodes/<int:node_id>/reindex", methods=["POST"])
def api_node_reindex(node_id: int):
    res = core.reindex_node(node_id)
    if not res:
        return jsonify({"error": "Nó não encontrado"}), 404
    return jsonify(res)


@app.route("/api/thumbs/<path:filename>")
def api_thumb(filename: str):
    return send_from_directory(THUMBS_DIR, filename)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    body = request.get_json(silent=True) or {}
    message = (body.get("message") or "").strip()
    history = body.get("history") or []
    res = core.answer(message, history=history, legacy_agent=legacy_agent)
    return jsonify(res)


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    limit = min(30, max(1, int(request.args.get("limit", 12))))
    return jsonify({"query": q, "results": core.search(q, limit=limit)})


@app.route("/api/entities")
def api_entities():
    q = request.args.get("q", "").strip()
    limit = min(150, max(10, int(request.args.get("limit", 60))))
    return jsonify({"entities": core.list_entities(query=q, limit=limit)})


@app.route("/api/ingest/text", methods=["POST"])
def api_ingest_text():
    body = request.get_json(silent=True) or {}
    title = (body.get("title") or "").strip() or f"Nota {time.strftime('%H:%M:%S')}"
    text = (body.get("text") or "").strip()
    tags = (body.get("tags") or "").strip()
    stype = body.get("source_type") or ("markdown" if ("# " in text or "## " in text) else "texto")
    if not text:
        return jsonify({"error": "Digite ou cole algum conteúdo antes de treinar."}), 400
    res = core.add_node(title=title, text=text, source_type=stype, tags=tags, is_markdown=(stype == "markdown"))
    return jsonify(res)


@app.route("/api/ingest/file", methods=["POST"])
def api_ingest_file():
    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"error": "Nenhum arquivo enviado."}), 400
    caption = (request.form.get("caption") or "").strip()
    tags = (request.form.get("tags") or "").strip()
    results = []
    for f in files:
        orig_name = Path(f.filename or "arquivo.txt").name
        ext = Path(orig_name).suffix.lower()
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
                tmp = Path(tf.name)
                f.save(tmp)
            if ext in IMAGE_EXTS:
                r = ingest_image(core, tmp, THUMBS_DIR, caption=caption, original_name=orig_name, tags=tags)
            else:
                r = ingest_file(core, tmp, THUMBS_DIR, original_name=orig_name, tags=tags)
            results.append({"file": orig_name, "ok": True, **r})
        except Exception as exc:
            results.append({"file": orig_name, "ok": False, "error": str(exc)})
        finally:
            if tmp and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return jsonify({"results": results})


@app.route("/api/ingest/folder", methods=["POST"])
def api_ingest_folder():
    body = request.get_json(silent=True) or {}
    folder = (body.get("path") or "").strip()
    tags = (body.get("tags") or "").strip()
    max_files = min(300, max(5, int(body.get("max_files", 150))))
    if not folder:
        return jsonify({"error": "Informe o caminho da pasta."}), 400
    try:
        res = ingest_folder(core, folder, THUMBS_DIR, max_files=max_files, tags=tags)
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/train", methods=["POST"])
def api_train():
    res = core.optimize_core()
    return jsonify(res)


@app.route("/api/autotrain/start", methods=["POST"])
def api_autotrain_start():
    body = request.get_json(silent=True) or {}
    lang = body.get("lang", "pt")
    interval = float(body.get("interval", 4.0))
    return jsonify(auto_trainer.start(lang_mode=lang, interval=interval))


@app.route("/api/autotrain/stop", methods=["POST"])
def api_autotrain_stop():
    return jsonify(auto_trainer.stop())


@app.route("/api/autotrain/once", methods=["POST"])
def api_autotrain_once():
    body = request.get_json(silent=True) or {}
    lang = body.get("lang", "pt")
    return jsonify(auto_trainer.step_once(lang_mode=lang))


@app.route("/api/events")
def api_events():
    since = int(request.args.get("since", 0))
    return jsonify({"events": core.get_events(since_id=since), "auto_train": auto_trainer.status()})


@app.route("/api/export")
def api_export():
    snap = core.export_snapshot()
    payload = json.dumps(snap, ensure_ascii=False, indent=2)
    return Response(payload, mimetype="application/json", headers={"Content-Disposition": "attachment; filename=consalex_neural_core_backup.json"})


if __name__ == "__main__":
    port = int(os.environ.get("CONSALEX_PORT", "7860"))
    print(f"[ConsAlex Neural Studio] Servidor ativo em http://127.0.0.1:{port}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)
