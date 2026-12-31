import time
import unittest
from unittest.mock import Mock

from flashrag.retriever import MultiRetrieverRouter


class FakeRetriever:
    def __init__(self, name, delay, doc_ids):
        self.retrieval_method = name
        self.corpus_path = "corpus.jsonl"
        self.delay = delay
        self.doc_ids = doc_ids

    def docs(self):
        return [{"id": doc_id, "contents": doc_id} for doc_id in self.doc_ids]

    def search(self, query, return_score=False):
        time.sleep(self.delay)
        docs = self.docs()
        return (docs, [1.0] * len(docs)) if return_score else docs

    def batch_search(self, query, return_score=False):
        time.sleep(self.delay)
        docs = [self.docs() for _ in query]
        return (docs, [[1.0] * len(self.doc_ids) for _ in query]) if return_score else docs


class TestMultiRetrieverOrder(unittest.TestCase):
    """The first retriever in the list finishes last, so completion order and list order differ."""

    def router(self, merge_method):
        router = object.__new__(MultiRetrieverRouter)
        router.merge_method = merge_method
        router.final_topk = 3
        router.retriever_list = [
            FakeRetriever("e5", 0.2, ["e1", "e2"]),
            FakeRetriever("bm25", 0.0, ["b1", "b2"]),
        ]
        return router

    def test_concat_follows_retriever_list_order(self):
        router = self.router("concat")
        self.assertEqual([doc["id"] for doc in router.search("q")], ["e1", "e2", "b1", "b2"])
        results = router.batch_search(["q1", "q2"])
        self.assertEqual([[doc["id"] for doc in docs] for docs in results], [["e1", "e2", "b1", "b2"]] * 2)

    def test_failed_retriever_does_not_merge_different_queries(self):
        router = self.router("concat")
        first, second = router.retriever_list
        first.batch_search = Mock(side_effect=RuntimeError("backend unavailable"))
        second.batch_search = Mock(return_value=(
            [[{"id": "a"}], [{"id": "b"}]],
            [[0.8], [0.2]],
        ))

        results, scores = router.batch_search(["q1", "q2"], return_score=True)
        self.assertEqual([[doc["id"] for doc in docs] for docs in results], [["a"], ["b"]])
        self.assertEqual(scores, [[0.8], [0.2]])

    def test_empty_search_is_not_a_failure(self):
        router = self.router("concat")
        for retriever in router.retriever_list:
            retriever.doc_ids = []
        self.assertEqual(router.search("q", return_score=True), ([], []))

    def test_all_retrievers_failed(self):
        router = self.router("rrf")
        for retriever in router.retriever_list:
            retriever.batch_search = Mock(side_effect=RuntimeError("backend unavailable"))

        with self.assertRaisesRegex(RuntimeError, "All retrievers failed"):
            router.batch_search(["q1", "q2"])

    def test_rrf_ties_follow_retriever_list_order(self):
        # e2 and b2 both score 1 / (60 + 2); the third slot goes to the earlier retriever's doc.
        router = self.router("rrf")
        self.assertEqual([doc["id"] for doc in router.search("q")], ["e1", "b1", "e2"])
        results = router.batch_search(["q1", "q2"])
        self.assertEqual([[doc["id"] for doc in docs] for docs in results], [["e1", "b1", "e2"]] * 2)


if __name__ == "__main__":
    unittest.main()
