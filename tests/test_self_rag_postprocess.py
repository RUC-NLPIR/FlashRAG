import unittest
from types import SimpleNamespace

from flashrag.dataset import Dataset
from flashrag.pipeline import SelfRAGPipeline


class FakeRetriever:
    def batch_search(self, queries):
        return [[] for _ in queries]


class FakePromptTemplate:
    def get_string(self, question):
        return question


class FakeGenerator:
    def __init__(self, texts):
        self.texts = texts

    def generate(self, prompts, **kwargs):
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in self.texts]


def build_pipeline():
    return SelfRAGPipeline.__new__(SelfRAGPipeline)


class TestSelfRAGPostprocess(unittest.TestCase):
    def test_prediction_without_text_is_empty(self):
        pipeline = build_pipeline()

        for pred in ["", " \n", "</s>", "[No Retrieval][Utility:5]</s>", "[Relevant]<|endoftext|>"]:
            with self.subTest(pred=pred):
                self.assertEqual(pipeline.postprocess_prediction(pred), "")

    def test_prediction_with_text_is_unchanged(self):
        pipeline = build_pipeline()

        cases = {
            "[No Retrieval]Paris.[Utility:5]</s>": "Paris.",
            "#Paris": "Paris",
            ":Paris": "Paris",
            "#": "",
            "It is Paris.It is big.": "It is Paris. It is big.",
        }
        for pred, expected in cases.items():
            with self.subTest(pred=pred):
                self.assertEqual(pipeline.postprocess_prediction(pred), expected)

    def test_run_keeps_other_answers_when_one_prediction_has_no_text(self):
        pipeline = build_pipeline()
        pipeline.mode = "no_retrieval"
        pipeline.retriever = FakeRetriever()
        pipeline.prompt_template = FakePromptTemplate()
        pipeline.generator = FakeGenerator(["Paris.[Utility:5]</s>", "[Utility:1]</s>"])
        dataset = Dataset(
            config={"dataset_name": "test"},
            data=[{"id": "1", "question": "q1"}, {"id": "2", "question": "q2"}],
        )

        result = pipeline.run_batch_pred(dataset)

        self.assertEqual(result.pred, ["Paris.", ""])


if __name__ == "__main__":
    unittest.main()
