import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mini_rag.index import TfidfIndex, tokenize
from mini_rag.cli import main


DOCS = {
    "cloudflare.md": "الموقع بيشتغل على Cloudflare Workers.\nالخطة المجانية فيها حد للكتابة اليومية.",
    "video.md": "توليد الفيديو محتاج كارت جرافيك.\nالموديل الصغير بيشتغل على CPU ببطء.",
    "search.md": "البحث بيجيب المصادر جنب الرد.\nالردود الحساسة للوقت مش بتتخزن.",
}


def build_index() -> TfidfIndex:
    index = TfidfIndex()
    for name, text in DOCS.items():
        index.add_document(name, text, source=name, start_line=1)
    return index.build()


class TestTokenizer(unittest.TestCase):
    def test_normalizes_and_drops_stopwords(self):
        self.assertEqual(tokenize("الإصدار الجديد في الموقع"), ["الاصدار", "الجديد", "الموقع"])

    def test_drops_single_letters(self):
        self.assertEqual(tokenize("a b cd"), ["cd"])


class TestSearch(unittest.TestCase):
    def test_finds_the_right_document(self):
        hits = build_index().search("توليد الفيديو على كارت جرافيك")
        self.assertTrue(hits)
        self.assertEqual(hits[0].source, "video.md")

    def test_scores_are_ordered(self):
        hits = build_index().search("Cloudflare خطة مجانية", k=3)
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_match_returns_empty(self):
        self.assertEqual(build_index().search("طبخة كشري"), [])

    def test_empty_query_returns_empty(self):
        self.assertEqual(build_index().search("في من"), [])

    def test_citation_fields_present(self):
        hit = build_index().search("المصادر")[0]
        self.assertEqual(hit.source, "search.md")
        self.assertGreaterEqual(hit.start_line, 1)


class TestPersistence(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        index = build_index()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            index.save(path)
            restored = TfidfIndex.load(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(restored.search("توليد الفيديو")[0].source, "video.md")
        self.assertIn("passages", payload)
        self.assertEqual(len(payload["passages"]), 3)


class TestCli(unittest.TestCase):
    def test_index_then_ask(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "docs"
            folder.mkdir()
            for name, text in DOCS.items():
                (folder / name).write_text(text, encoding="utf-8")
            index_path = str(Path(tmp) / "index.json")
            self.assertEqual(main(["index", str(folder), "--out", index_path]), 0)
            result = subprocess.run(
                [sys.executable, "-m", "mini_rag.cli", "ask", "كارت جرافيك", "--index", index_path],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("video.md", result.stdout)

    def test_ask_without_match_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = build_index()
            path = str(Path(tmp) / "index.json")
            index.save(path)
            self.assertEqual(main(["ask", "طبخة كشري", "--index", path]), 1)


if __name__ == "__main__":
    unittest.main()
