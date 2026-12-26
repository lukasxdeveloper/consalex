# ConsAlex Neural Studio

[![CI](https://github.com/lukasxdeveloper/consalex/actions/workflows/ci.yml/badge.svg)](https://github.com/lukasxdeveloper/consalex/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v2.0.0-f4a83a.svg)](https://github.com/lukasxdeveloper/consalex/releases/tag/v2.0.0)

**ConsAlex Neural Studio** is a 100% offline, local-first AI workbench. It learns from the text, Markdown, folders and images you feed it, answers questions from that knowledge with SQLite FTS5 + BM25 retrieval, and shows everything it has learned as a living **3D golden neural core** in your browser.

No cloud LLM, no API keys, no model downloads. The whole brain is a single SQLite file on your disk.

![ConsAlex Neural Studio: chat answering questions with cited sample_corpus sources on the left, and the live 3D golden neural core with node, chunk, filament and entity stats on the right](docs/assets/consalex-studio.png)

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/lukasxdeveloper/consalex.git
cd consalex
pip install -r requirements.txt
python web_app.py
```

Open <http://127.0.0.1:7860>. On Windows you can also double-click `Iniciar_ConsAlex.bat`.

## Quick usage example

In the UI, find the **Alimentar Pasta Inteira** card, enter `sample_corpus`, click **Absorver Pasta**, and watch the golden core grow and connect filaments. Then ask a question in the chat, or click the core to inspect what it learned.

The same flow through the REST API, from a second terminal:

```bash
# Train on the bundled sample corpus (4 Markdown files, 16 chunks)
curl -X POST http://127.0.0.1:7860/api/ingest/folder -H "Content-Type: application/json" -d '{"path":"sample_corpus"}'

# Ask the core a question; the reply cites its sources
curl -X POST http://127.0.0.1:7860/api/chat -H "Content-Type: application/json" -d '{"message":"How does BM25 ranking work in SQLite FTS5?"}'
```

The legacy Tkinter desktop interface is still included as `app.py` (`python app.py`); it needs a trained `model/` built from your own `corpus/`.

## Highlights

### 3D J.A.R.V.I.S.-style Golden Neural Core

- Rendered with **pure HTML5 Canvas**: zero external libraries and zero CDN requests, so the UI works fully offline.
- The core **rotates continuously**, **grows** as new knowledge is trained, and links related topics with golden **synaptic filaments**.
- Live energy pulses animate whenever a new source is learned, a folder is absorbed, or the core is optimized.
- **Click the core** to expand it into a fullscreen holographic explorer: orbit in 360°, zoom, filter by source type (`Text`, `Markdown`, `Folder`, `Image`, `Auto-Train`, `Corpus`), and inspect every trained node, including its chunks, entities, image thumbnails with OCR text, and connections. Nodes can be reindexed or deleted from the inspector.

### Hybrid brain: SQLite FTS5 / BM25 + entity graph

- Every source becomes a **node**; long documents are split into heading-aware **chunks** indexed in an **FTS5** table.
- Search combines **BM25** column-weighted ranking with token overlap, title boosts, source-type boosts and learned node weights.
- Entities and definitions are extracted from each source and stored in an entity table; nodes that share keywords or entities are connected by weighted **edges** (the synaptic filaments).
- **Optimize** recomputes the filament graph with IDF-weighted shared terms and updates node weights and coherence.
- A safe **AST math evaluator** answers arithmetic questions without ever calling `eval`.
- The optional legacy ConsAlex engine (trigram language model, dialogue memory, tools) is attached automatically when a trained `model/` exists, and the studio runs standalone when it does not.

### Multi-format ingestion

| Input | How it is learned |
| --- | --- |
| Plain text | Pasted directly in the UI or sent to the API |
| Markdown | Split by headings; each chunk keeps its section title |
| Files | Text, Markdown, source code, JSON, CSV, HTML and more |
| Folders | Recursive scan that skips `.git`, `node_modules`, build folders, virtualenvs, binaries and files over 2 MB |
| Images | Dimensions, dominant colour palette and brightness via Pillow, plus **offline Windows 11 WinRT OCR** text extraction; on Linux/macOS the image metadata is still learned and OCR is skipped gracefully |

Duplicate content is detected by hash and never trained twice.

### Wikipedia Auto-Train

The **Auto-Train** button starts a background learner that fetches random Wikipedia articles (PT, EN, or PT + EN), skips stubs and disambiguation pages, stores a clean copy, and feeds each article into the core in real time. Without internet it reports offline mode and the local base keeps working.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `CONSALEX_PORT` | `7860` | HTTP port (the server binds to `127.0.0.1` only) |
| `CONSALEX_DATA_DIR` | `./data` | SQLite database and image thumbnails |
| `CONSALEX_CORPUS_DIR` | `./corpus` | Optional seed corpus and Auto-Train article copies |
| `CONSALEX_MODEL_DIR` | `./model` | Optional legacy engine model |

## REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Studio web UI |
| `GET` | `/api/health` | Health check, node/edge counts, Auto-Train status |
| `GET` | `/api/stats` | Core statistics: nodes, chunks, edges, entities, growth, recent runs |
| `GET` | `/api/core/graph` | Nodes and synaptic edges for the 3D core (`limit`, `type`, `q`) |
| `GET` | `/api/nodes` | List trained nodes (`type`, `q`, `limit`, `offset`) |
| `GET` | `/api/nodes/<id>` | Node detail: chunks, entities, facts, metadata, neighbours |
| `DELETE` | `/api/nodes/<id>` | Delete a node and its FTS rows, entities and edges |
| `POST` | `/api/nodes/<id>/reindex` | Re-extract keywords/entities and relink filaments |
| `POST` | `/api/chat` | Ask the core (`{"message": "...", "history": []}`) |
| `GET` | `/api/search` | Ranked FTS5/BM25 search (`q`, `limit`) |
| `GET` | `/api/entities` | Entity and concept map (`q`, `limit`) |
| `POST` | `/api/ingest/text` | Train from text or Markdown (`title`, `text`, `tags`, `source_type`) |
| `POST` | `/api/ingest/file` | Upload files or images (`multipart/form-data`) |
| `POST` | `/api/ingest/folder` | Recursively ingest a local folder (`path`, `tags`, `max_files`) |
| `POST` | `/api/train` | Optimize the synaptic graph |
| `POST` | `/api/autotrain/start` | Start Auto-Train (`lang`: `pt`, `en`, `both`; `interval`) |
| `POST` | `/api/autotrain/stop` | Stop Auto-Train |
| `POST` | `/api/autotrain/once` | Learn one random Wikipedia article |
| `GET` | `/api/events` | Live learning events (`since`) |
| `GET` | `/api/export` | Export a JSON snapshot of nodes and edges |
| `GET` | `/api/thumbs/<file>` | Image thumbnails |

## Project layout

```
consalex/
├── consalex/            # engine: neural core, ingestor, auto-train, legacy modules
│   ├── neural_core.py   # SQLite FTS5 + BM25 + entity graph + safe math
│   ├── ingestor.py      # text, Markdown, folders, images (Pillow + WinRT OCR)
│   └── autotrain.py     # random Wikipedia Auto-Train
├── static/              # UI: index.html, style.css, app.js, core3d.js (Canvas 3D core)
├── sample_corpus/       # small English Markdown corpus to try folder ingestion
├── tests/               # test suite
├── web_app.py           # Flask server
├── app.py               # legacy Tkinter desktop UI
└── Iniciar_ConsAlex.bat # Windows launcher
```

## Tests

```bash
pip install pytest
python -m pytest -v
```

The suite covers ingestion, deduplication, BM25 ranking, safe math, synaptic edges, deletion, stats, Markdown and folder ingestion, image metadata with OCR fallback, and the Flask API. CI runs it on Python 3.10, 3.11 and 3.12.

## Privacy

Everything stays on your machine. The server listens on localhost only. The only network feature is Auto-Train, which contacts Wikipedia only when you start it. `corpus/`, `data/`, `model/` and database files are ignored by git.

## License

[MIT](LICENSE) © 2026 LukasX · [LukasX Games](https://lukasxgames.vercel.app)
