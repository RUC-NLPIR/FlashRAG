import json
import tempfile
import unittest
from pathlib import Path

from flashrag.retriever import BM25Retriever
from flashrag.retriever.index_builder import Index_Builder


class TestBM25sStemming(unittest.TestCase):
    def test_queries_are_stemmed_like_the_index(self):
        contents = [
            "Farms\nWheat and barley need rain",
            "Growth\nA city grew quickly",
            "Music\nThe violin has four strings",
        ]
        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            corpus_path.write_text(
                "".join(json.dumps({"id": str(i), "contents": text}) + "\n" for i, text in enumerate(contents))
            )
            Index_Builder(
                retrieval_method="bm25",
                model_path=None,
                corpus_path=str(corpus_path),
                save_dir=directory,
                max_length=32,
                batch_size=8,
                use_fp16=False,
                bm25_backend="bm25s",
            ).build_index()
            retriever = BM25Retriever(
                {
                    "retrieval_method": "bm25",
                    "retrieval_topk": 1,
                    "index_path": str(Path(directory) / "bm25"),
                    "corpus_path": str(corpus_path),
                    "save_retrieval_cache": False,
                    "use_retrieval_cache": False,
                    "retrieval_cache_path": None,
                    "save_dir": directory,
                    "use_reranker": False,
                    "bm25_backend": "bm25s",
                    "silent_retrieval": True,
                }
            )

            docs, scores = retriever.search("cities", return_score=True)
            batch_docs, batch_scores = retriever.batch_search(["cities", "string"], return_score=True)

        self.assertEqual(docs[0]["id"], "1")
        self.assertGreater(scores[0], 0)
        self.assertEqual([row[0]["id"] for row in batch_docs], ["1", "2"])
        self.assertTrue(all(row[0] > 0 for row in batch_scores))


if __name__ == "__main__":
    unittest.main()
