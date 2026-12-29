import unittest
from unittest.mock import Mock

from flashrag.dataset import Dataset
from flashrag.pipeline.active_pipeline import IRCOTPipeline


def docs(*ids):
    return [{"id": i, "contents": f"Title {i}\nText {i}"} for i in ids]


class TestIRCOTRetrievalOrder(unittest.TestCase):
    def test_reported_documents_are_sorted_best_first(self):
        config = {"device": "cpu", "save_retrieval_cache": False, "dataset_name": "test"}
        config.update({"metrics": [], "save_dir": ".", "save_metric_score": False, "save_intermediate_data": False})
        retriever = Mock()
        retriever.batch_search.side_effect = [
            ([docs("a", "b"), docs("e", "f")], [[0.9, 0.3], [0.2, 0.8]]),
            ([docs("c", "b", "d")], [[0.7, 0.5, 0.1]]),
        ]
        generator = Mock()
        generator.generate.side_effect = [
            ["Ada was born in Paris.", "So the answer is: 1815."],
            ["So the answer is: France."],
        ]
        prompt_template = Mock()
        pipeline = IRCOTPipeline(config, prompt_template, retriever=retriever, generator=generator)
        dataset = Dataset(config, data=[{"question": "Which country?"}, {"question": "Which year?"}])

        pipeline.run_batch(dataset)

        self.assertEqual([doc["id"] for doc in dataset[0].retrieval_result], ["a", "c", "b", "d"])
        # one round only: the order of the retriever is kept
        self.assertEqual([doc["id"] for doc in dataset[1].retrieval_result], ["e", "f"])
        # the prompt keeps the best document next to the question
        prompt_docs = prompt_template.get_string.call_args.kwargs["retrieval_result"]
        self.assertEqual([doc["id"] for doc in prompt_docs], ["d", "b", "c", "a"])


if __name__ == "__main__":
    unittest.main()
