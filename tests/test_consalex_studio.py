"""Test suite for ConsAlex Neural Studio v2.0.0.

Covers the NeuralCore (ingestion, deduplication, FTS5/BM25 ranking, safe math,
synaptic edges, deletion, stats), the multi-format Ingestor (Markdown, folders,
Pillow image metadata with graceful OCR fallback) and the Flask web API.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep the Flask app's runtime files out of the repository while testing.
_TMP_HOME = tempfile.mkdtemp(prefix="consalex_test_")
os.environ.setdefault("CONSALEX_DATA_DIR", str(Path(_TMP_HOME) / "data"))
os.environ.setdefault("CONSALEX_CORPUS_DIR", str(Path(_TMP_HOME) / "corpus"))
os.environ.setdefault("CONSALEX_MODEL_DIR", str(Path(_TMP_HOME) / "model"))

from consalex.neural_core import (  # noqa: E402
    NeuralCore,
    _try_safe_math,
    chunk_text,
)
from consalex import ingestor  # noqa: E402

SAMPLE = ROOT / "sample_corpus"

VULKAN = (
    "Vulkan is a low-level cross-platform graphics API. Vulkan pipelines bundle shader stages "
    "compiled to SPIR-V. The swapchain presents rendered images to the window using semaphores and fences."
)
SQLITE = (
    "SQLite FTS5 is a full-text search extension. BM25 ranking scores documents by term frequency, "
    "inverse document frequency and document length. SQLite stores everything in a single database file."
)
COOKING = (
    "Sourdough bread needs flour, water, salt and a lively starter. Long fermentation develops flavour "
    "and an open crumb. A hot Dutch oven gives the crust its deep colour."
)


class NeuralCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.core = NeuralCore(Path(self.tmp.name) / "core.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_ingestion_creates_node_and_chunks(self):
        res = self.core.add_node(title="Vulkan Graphics", text=VULKAN, source_type="texto")
        self.assertFalse(res["duplicate"])
        self.assertGreaterEqual(res["chunks"], 1)
        stats = self.core.get_stats()
        self.assertEqual(stats["total_nodes"], 1)
        self.assertEqual(stats["total_chunks"], res["chunks"])
        self.assertEqual(stats["by_type"]["texto"], 1)

    def test_empty_content_rejected(self):
        with self.assertRaises(ValueError):
            self.core.add_node(title="Empty", text="   ")

    def test_deduplication(self):
        first = self.core.add_node(title="SQLite", text=SQLITE)
        second = self.core.add_node(title="SQLite", text=SQLITE)
        self.assertTrue(second["duplicate"])
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(self.core.get_stats()["total_nodes"], 1)

    def test_fts5_bm25_ranking(self):
        self.core.add_node(title="Vulkan Graphics", text=VULKAN)
        self.core.add_node(title="SQLite FTS5 and BM25", text=SQLITE)
        self.core.add_node(title="Sourdough Bread", text=COOKING)
        hits = self.core.search("BM25 ranking SQLite")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["title"], "SQLite FTS5 and BM25")
        hits = self.core.search("swapchain semaphores Vulkan")
        self.assertEqual(hits[0]["title"], "Vulkan Graphics")
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(self.core.search(""), [])
        self.assertEqual(self.core.search("zzzqqqxxx"), [])

    def test_search_survives_query_punctuation(self):
        self.core.add_node(title="SQLite FTS5 and BM25", text=SQLITE)
        hits = self.core.search('sqlite "fts5 (bm25) * :')
        self.assertTrue(hits)

    def test_safe_ast_math(self):
        self.assertIn("14", _try_safe_math("quanto é 2 + 3 * 4?"))
        self.assertIn("1024", _try_safe_math("2 ^ 10"))
        self.assertIsNone(_try_safe_math("hello world"))
        self.assertIsNone(_try_safe_math("__import__('os').system('echo hi') + 1"))
        self.assertIsNone(_try_safe_math("(1).__class__ + 2"))
        ans = self.core.answer("12 * 12")
        self.assertEqual(ans["mode"], "tool:calcular")
        self.assertIn("144", ans["reply"])

    def test_math_division_by_zero_is_safe(self):
        self.assertIsNone(_try_safe_math("1 / 0"))

    def test_synaptic_filament_edges(self):
        a = self.core.add_node(title="SQLite FTS5 and BM25", text=SQLITE, source_type="markdown")
        b = self.core.add_node(
            title="Search Ranking Notes",
            text="BM25 ranking in SQLite FTS5 full-text search rewards rare terms and normalizes document length.",
            source_type="markdown",
        )
        self.core.add_node(title="Sourdough Bread", text=COOKING)
        self.assertGreaterEqual(b["edges"], 1)
        self.assertIn(a["id"], b["neighbors"])
        graph = self.core.get_graph()
        self.assertEqual(len(graph["nodes"]), 3)
        pairs = {frozenset((e["src"], e["dst"])) for e in graph["edges"]}
        self.assertIn(frozenset((a["id"], b["id"])), pairs)
        detail = self.core.get_node_detail(a["id"])
        self.assertTrue(any(n["id"] == b["id"] for n in detail["neighbors"]))

    def test_optimize_core_rebuilds_edges(self):
        self.core.add_node(title="SQLite FTS5 and BM25", text=SQLITE)
        self.core.add_node(title="Search Ranking Notes", text="BM25 ranking in SQLite FTS5 search rewards rare terms.")
        res = self.core.optimize_core()
        self.assertEqual(res["total_nodes"], 2)
        self.assertIn("coherence", res)

    def test_node_deletion_cleans_fts_and_edges(self):
        a = self.core.add_node(title="SQLite FTS5 and BM25", text=SQLITE)
        self.core.add_node(title="Search Ranking Notes", text="BM25 ranking in SQLite FTS5 search rewards rare terms.")
        self.assertTrue(self.core.delete_node(a["id"]))
        self.assertFalse(self.core.delete_node(a["id"]))
        self.assertIsNone(self.core.get_node_detail(a["id"]))
        titles = [h["title"] for h in self.core.search("BM25")]
        self.assertNotIn("SQLite FTS5 and BM25", titles)
        stats = self.core.get_stats()
        self.assertEqual(stats["total_nodes"], 1)
        graph = self.core.get_graph()
        ids = {n["id"] for n in graph["nodes"]}
        for e in graph["edges"]:
            self.assertIn(e["src"], ids)
            self.assertIn(e["dst"], ids)

    def test_stats_and_growth(self):
        empty = self.core.get_stats()
        self.assertEqual(empty["total_nodes"], 0)
        for i in range(5):
            self.core.add_node(title=f"Note {i}", text=f"{VULKAN} Unique marker number {i} about graphics.")
        st = self.core.get_stats()
        self.assertEqual(st["total_nodes"], 5)
        self.assertGreater(st["total_entities"], 0)
        self.assertGreater(st["growth_level"], empty["growth_level"])
        self.assertLessEqual(st["growth_level"], 100)

    def test_answer_uses_trained_knowledge(self):
        self.core.add_node(title="Vulkan Graphics", text=VULKAN, source_type="markdown")
        ans = self.core.answer("What is Vulkan?")
        self.assertIn("reply", ans)
        self.assertTrue(ans["sources"])
        self.assertEqual(ans["sources"][0]["title"], "Vulkan Graphics")

    def test_heading_aware_markdown_chunking(self):
        md = "# Title\n\nIntro paragraph about local AI systems and retrieval.\n\n## Alpha Section\n\nAlpha body text about sqlite.\n\n## Beta Section\n\nBeta body text about vulkan.\n"
        chunks = chunk_text(md, title="Doc", is_markdown=True)
        headings = [c["heading"] for c in chunks]
        self.assertIn("Alpha Section", headings)
        self.assertIn("Beta Section", headings)
        alpha = next(c for c in chunks if c["heading"] == "Alpha Section")
        self.assertIn("sqlite", alpha["text"])
        self.assertNotIn("vulkan", alpha["text"])


class IngestorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.core = NeuralCore(self.base / "core.db")
        self.thumbs = self.base / "thumbs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_markdown_file_ingestion_is_heading_aware(self):
        res = ingestor.ingest_file(self.core, SAMPLE / "sqlite-fts5-bm25.md", self.thumbs)
        self.assertEqual(res["source_type"], "markdown")
        detail = self.core.get_node_detail(res["id"])
        headings = {c["heading"] for c in detail["chunks"]}
        self.assertIn("BM25 ranking", headings)

    def test_recursive_folder_ingestion_on_sample_corpus(self):
        nested = self.base / "folder" / "nested"
        nested.mkdir(parents=True)
        (nested / "extra.txt").write_text("Nested note about knowledge graphs and synaptic filaments between nodes.", encoding="utf-8")
        (self.base / "folder" / "node_modules").mkdir()
        (self.base / "folder" / "node_modules" / "skip.md").write_text("# Skip me\n\nThis should not be ingested at all.", encoding="utf-8")
        (self.base / "folder" / "binary.bin").write_bytes(b"\x00\x01\x02")
        for p in SAMPLE.glob("*.md"):
            (self.base / "folder" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        res = ingestor.ingest_folder(self.core, self.base / "folder", self.thumbs)
        expected = len(list(SAMPLE.glob("*.md"))) + 1
        self.assertEqual(res["ingested"], expected)
        self.assertEqual(res["errors"], 0)
        titles = [n["title"] for n in self.core.get_graph(limit=100)["nodes"]]
        self.assertFalse(any("skip" in t.lower() for t in titles))
        again = ingestor.ingest_folder(self.core, self.base / "folder", self.thumbs)
        self.assertEqual(again["ingested"], 0)

    def test_missing_folder_raises(self):
        with self.assertRaises(ValueError):
            ingestor.ingest_folder(self.core, self.base / "does-not-exist", self.thumbs)

    def test_image_metadata_with_ocr_fallback(self):
        from PIL import Image, ImageDraw

        img_path = self.base / "golden_core.png"
        im = Image.new("RGB", (320, 200), (235, 175, 35))
        ImageDraw.Draw(im).rectangle((20, 20, 120, 90), fill=(20, 20, 30))
        im.save(img_path)
        res = ingestor.ingest_image(self.core, img_path, self.thumbs, caption="Golden neural core screenshot")
        self.assertEqual(res["source_type"], "imagem")
        self.assertEqual(res["dimensions"], "320x200")
        detail = self.core.get_node_detail(res["id"])
        meta = detail["metadata"]
        self.assertEqual((meta["width"], meta["height"]), (320, 200))
        self.assertTrue(meta["colors"])
        self.assertTrue(Path(meta["thumb_path"]).is_file())
        if os.name != "nt":
            self.assertEqual(ingestor.run_winrt_ocr(img_path), "")
            self.assertEqual(res["ocr_chars"], 0)
        self.assertEqual(self.core.get_stats()["by_type"]["imagem"], 1)

    def test_unsupported_extension_rejected(self):
        bad = self.base / "archive.zip"
        bad.write_bytes(b"PK")
        with self.assertRaises(ValueError):
            ingestor.ingest_file(self.core, bad, self.thumbs)


class WebAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import web_app

        cls.web_app = web_app
        web_app.app.config["TESTING"] = True
        cls.client = web_app.app.test_client()

    def test_index_serves_studio_ui(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"ConsAlex", r.data)
        r.close()

    def test_static_assets(self):
        for name in ("style.css", "core3d.js", "app.js"):
            r = self.client.get(f"/static/{name}")
            self.assertEqual(r.status_code, 200, name)
            r.close()

    def test_health_and_stats(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["ok"])
        r = self.client.get("/api/stats")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        for key in ("total_nodes", "total_chunks", "total_edges", "total_entities", "growth_level", "by_type"):
            self.assertIn(key, data)

    def test_ingest_graph_chat_delete_flow(self):
        r = self.client.post("/api/ingest/text", json={
            "title": "Knowledge Graphs",
            "text": "# Knowledge Graphs\n\nA knowledge graph represents information as nodes and edges. "
                    "Entity extraction finds names and defined terms inside text documents.",
            "source_type": "markdown",
        })
        self.assertEqual(r.status_code, 200)
        node_id = r.get_json()["id"]

        r = self.client.post("/api/ingest/text", json={"title": "Empty", "text": ""})
        self.assertEqual(r.status_code, 400)

        r = self.client.get("/api/core/graph")
        self.assertEqual(r.status_code, 200)
        graph = r.get_json()
        self.assertIn(node_id, {n["id"] for n in graph["nodes"]})
        self.assertIn("edges", graph)

        r = self.client.post("/api/chat", json={"message": "What is a knowledge graph?"})
        self.assertEqual(r.status_code, 200)
        chat = r.get_json()
        self.assertTrue(chat["reply"])
        self.assertIn("sources", chat)

        r = self.client.get("/api/nodes/%d" % node_id)
        self.assertEqual(r.status_code, 200)

        r = self.client.delete(f"/api/nodes/{node_id}")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["ok"])
        r = self.client.delete(f"/api/nodes/{node_id}")
        self.assertEqual(r.status_code, 404)
        r = self.client.get(f"/api/nodes/{node_id}")
        self.assertEqual(r.status_code, 404)

    def test_folder_ingest_sample_corpus_via_api(self):
        r = self.client.post("/api/ingest/folder", json={"path": str(SAMPLE)})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertGreaterEqual(data["ingested"] + data["skipped"], len(list(SAMPLE.glob("*.md"))))
        r = self.client.post("/api/ingest/folder", json={"path": ""})
        self.assertEqual(r.status_code, 400)
        r = self.client.get("/api/search?q=vulkan%20swapchain")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["results"])

    def test_train_endpoint(self):
        r = self.client.post("/api/train")
        self.assertEqual(r.status_code, 200)
        self.assertIn("edges_built", r.get_json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
