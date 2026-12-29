from unittest.mock import Mock

import numpy as np
import pytest

from flashrag.retriever import BiReranker, BM25Retriever


@pytest.fixture
def reranker():
    ranker = object.__new__(BiReranker)
    ranker.topk = 1
    ranker.batch_size = 8
    ranker.encoder = Mock()
    return ranker


def test_bm25_no_hits_with_reranking(reranker):
    retriever = object.__new__(BM25Retriever)
    retriever.backend = "pyserini"
    retriever.topk = 5
    retriever.use_cache = retriever.save_cache = False
    retriever.use_reranker = True
    retriever.reranker = reranker
    retriever.searcher = Mock()
    retriever.searcher.search.return_value = []

    assert retriever.search("no hits", return_score=True) == ([], [])
    reranker.encoder.encode.assert_not_called()


def test_no_candidates_in_any_group(reranker):
    reranker.encoder.encode.return_value = np.ones((2, 1))
    docs, scores = reranker.rerank(["first", "second"], [[], []])
    assert docs == scores == [[], []]
    assert docs[0] is not docs[1] and docs[0] is not scores[0]
    reranker.encoder.encode.assert_not_called()


def test_empty_rerank_batch(reranker):
    assert reranker.rerank([], []) == ([], [])
    reranker.encoder.encode.assert_not_called()


def test_empty_group_preserves_other_queries_and_scores(reranker):
    reranker.encoder.encode.side_effect = [np.array([[1], [2], [3]]), np.array([[1], [2], [4]])]
    with pytest.warns(UserWarning, match="less than the topk"):
        docs, scores = reranker.rerank(["first", "second", "third"], [["a", "b"], [], ["c"]])
    assert docs == [["b"], [], ["c"]]
    assert scores == [[2.0], [], [12.0]]


def test_bi_scores_with_no_documents(reranker):
    assert reranker.get_rerank_scores(["a", "b"], [[], []], batch_size=2) == []
    reranker.encoder.encode.assert_not_called()


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_bi_scores_across_document_batches(reranker, batch_size):
    # The first group may span batches, and the last batch can contain
    # documents from both nonempty groups.
    queries = {"first": [1, 2], "empty": [0, 0], "last": [3, -1]}
    docs = {"a": [1, 0], "b": [0, 1], "c": [1, 1]}

    def encode(texts, is_query):
        vectors = queries if is_query else docs
        return np.array([vectors[text] for text in texts], dtype=np.float32)

    reranker.encoder.encode.side_effect = encode
    scores = reranker.get_rerank_scores(list(queries), [["a", "b", "c"], [], ["c", "b"]], batch_size)
    assert scores == [1, 2, 3, 2, -1]
