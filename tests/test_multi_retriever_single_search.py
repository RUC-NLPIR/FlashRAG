import unittest

from flashrag.retriever.reranker import BaseReranker
from flashrag.retriever.retriever import MultiRetrieverRouter


class FakeRetriever:
    corpus_path = "corpus.jsonl"

    def __init__(self, name, texts):
        self.retrieval_method = name
        self.texts = texts

    def docs(self):
        return [{"id": text, "contents": text} for text in self.texts]

    def search(self, query, return_score=False):
        docs = self.docs()
        return (docs, [1.0] * len(docs)) if return_score else docs

    def batch_search(self, query, return_score=False):
        docs = [self.docs() for _ in query]
        return (docs, [[1.0] * len(self.texts) for _ in query]) if return_score else docs


class LengthReranker(BaseReranker):
    """Scores a document by its length."""

    def get_rerank_scores(self, query_list, doc_list, batch_size):
        return [len(doc) for docs in doc_list for doc in docs]


class TestMultiRetrieverSingleSearch(unittest.TestCase):
    def setUp(self):
        self.router = object.__new__(MultiRetrieverRouter)
        self.router.merge_method = "rerank"
        self.router.final_topk = 2
        self.router.retriever_list = [FakeRetriever("e5", ["a", "bbb"]), FakeRetriever("bm25", ["cc"])]
        self.router.reranker = LengthReranker(
            {
                "rerank_model_name": "length",
                "rerank_model_path": None,
                "rerank_topk": 2,
                "rerank_max_length": 8,
                "rerank_batch_size": 8,
                "device": "cpu",
            }
        )

    def test_search_accepts_different_numbers_of_docs(self):
        for merge_method, expected in (("concat", ["a", "bbb", "cc"]), ("rrf", ["a", "cc"])):
            self.router.merge_method = merge_method
            with self.subTest(merge_method=merge_method):
                self.assertEqual([doc["id"] for doc in self.router.search("q")], expected)

    def test_rerank_search_returns_a_flat_list(self):
        self.router.retriever_list = [FakeRetriever("e5", ["bbb"]), FakeRetriever("bm25", ["cc"])]
        docs, scores = self.router.search("q", return_score=True)
        self.assertEqual([doc["id"] for doc in docs], ["bbb", "cc"])
        self.assertEqual(scores, [3.0, 2.0])
        self.assertEqual([doc["id"] for doc in self.router.search("q")], ["bbb", "cc"])

    def test_rerank_batch_search_keeps_one_list_per_query(self):
        for queries in (["q"], ["q1", "q2"]):
            docs, scores = self.router.batch_search(queries, return_score=True)
            self.assertEqual([[doc["id"] for doc in item] for item in docs], [["bbb", "cc"]] * len(queries))
            self.assertEqual(scores, [[3.0, 2.0]] * len(queries))


if __name__ == "__main__":
    unittest.main()
