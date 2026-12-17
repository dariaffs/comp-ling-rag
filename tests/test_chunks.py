import json
import unittest
from itertools import groupby
from pathlib import Path

from src.chunking import chunks, sentence_ends, spans


class ChunkTests(unittest.TestCase):
    def test_shared_pages(self):
        pages = {1: ["Предыдущая статья", "Без сосе-"], 2: ["да не проживёшь.", "Новая статья"]}
        row = dict(page=1, line=1, end_page=2, stop=1)
        result = list(chunks(pages, row))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "Без соседа не проживёшь.")
        self.assertEqual(result[0]["page_offsets"], {1: 0, 2: 8})

    def test_initials(self):
        text = "Письма Н. М. Карамзина. Следующее предложение."
        self.assertEqual(sentence_ends(text), [text.index("Следующее")])

    def test_no_gaps(self):
        for text in ["Предложение. " * 500, "a" * 4001, "Короткая статья"]:
            previous = 0
            for start, end in spans(text):
                self.assertTrue(start <= previous < end)
                self.assertLessEqual(end - start, 1500)
                self.assertLessEqual(previous - start, 200)
                previous = end
            self.assertEqual(previous, len(text))

    def test_corpus(self):
        formats = json.loads(Path("src/formats.json").read_text(encoding="utf-8"))
        seen = set()
        sources = set()
        with open("output/chunks.jsonl", encoding="utf-8") as file:
            for source, records in groupby(map(json.loads, file), lambda r: r["source"]):
                sources.add(source)
                articles = set()
                for article, parts in groupby(records, lambda r: r["article_id"]):
                    digest = article.split(":")[0]
                    self.assertNotIn(article, articles)
                    articles.add(article)
                    pages = set()
                    end = 0
                    for part in parts:
                        self.assertNotIn(part["chunk_id"], seen)
                        seen.add(part["chunk_id"])
                        start = part["char_start"]
                        self.assertTrue(start <= end < part["char_end"])
                        end = part["char_end"]
                        self.assertEqual(len(part["text"]), end - start)
                        self.assertLessEqual(end - start, 1500)
                        offsets = part["page_offsets"]
                        self.assertEqual(list(map(int, offsets)), list(range(part["page"], part["page_end"] + 1)))
                        self.assertEqual(offsets[str(part["page"])], 0)
                        self.assertLess(max(offsets.values()), len(part["text"]))
                        pages.update(map(int, offsets))
                    self.assertEqual(pages, set(range(part["article_start"], part["article_end"] + 1)))
                self.assertEqual(len(articles), formats[digest]["count"])
        self.assertEqual(sources, {p.name for p in Path("data").glob("*.pdf")})
