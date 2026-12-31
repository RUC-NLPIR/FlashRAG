import json
import tempfile
import unittest
import warnings
from pathlib import Path

from flashrag.retriever import BM25Retriever
from flashrag.retriever.index_builder import Index_Builder

CHINESE = [
    "长城\n长城是中国古代的军事防御工程，全长超过两万公里。",
    "北京大学\n北京大学创办于1898年，是中国近代第一所国立综合性大学。",
    "手机\n苹果公司在2007年发布了第一代iPhone手机，由乔布斯在旧金山展示。",
]
ENGLISH = ["Farms\nWheat and barley need rain", "Music\nThe violin has four strings"]


class TestBM25sChinese(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.corpus_path = self.directory / "corpus.jsonl"
        self.index_path = self.directory / "bm25"

    def build(self, contents):
        self.corpus_path.write_text(
            "".join(json.dumps({"id": str(i), "contents": text}) + "\n" for i, text in enumerate(contents)),
            encoding="utf-8",
        )
        Index_Builder(
            retrieval_method="bm25",
            model_path=None,
            corpus_path=str(self.corpus_path),
            save_dir=str(self.directory),
            max_length=32,
            batch_size=8,
            use_fp16=False,
            bm25_backend="bm25s",
        ).build_index()

    def load(self):
        return BM25Retriever(
            {
                "retrieval_method": "bm25",
                "retrieval_topk": 1,
                "index_path": str(self.index_path),
                "corpus_path": str(self.corpus_path),
                "save_retrieval_cache": False,
                "use_retrieval_cache": False,
                "retrieval_cache_path": None,
                "save_dir": str(self.directory),
                "use_reranker": False,
                "bm25_backend": "bm25s",
                "silent_retrieval": True,
            }
        )

    def test_question_finds_the_document_that_shares_words_with_it(self):
        self.build(CHINESE)
        retriever = self.load()

        docs, scores = retriever.search("北京大学是哪一年创办的？", return_score=True)
        self.assertEqual(docs[0]["id"], "1")
        self.assertGreater(scores[0], 0)

        questions = ["谁发布了iPhone？", "长城有多长？", "北京大学是哪一年创办的？"]
        docs, scores = retriever.batch_search(questions, return_score=True)
        self.assertEqual([row[0]["id"] for row in docs], ["2", "0", "1"])
        self.assertTrue(all(row[0] > 0 for row in scores))

    def test_index_without_a_saved_pattern_warns_and_is_searched_as_before(self):
        self.build(CHINESE)
        (self.index_path / "token_pattern.json").unlink()

        with self.assertWarnsRegex(UserWarning, "rebuild the index"):
            retriever = self.load()
        self.assertEqual(retriever.token_pattern, r"(?u)\b\w\w+\b")

    def test_english_corpus_keeps_the_default_pattern(self):
        # a Chinese index was in the same folder before
        self.build(CHINESE)
        self.build(ENGLISH)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            retriever = self.load()
        self.assertEqual(retriever.token_pattern, r"(?u)\b\w\w+\b")
        docs, scores = retriever.search("violin", return_score=True)
        self.assertEqual(docs[0]["id"], "1")
        self.assertGreater(scores[0], 0)


if __name__ == "__main__":
    unittest.main()
