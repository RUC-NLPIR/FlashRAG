import unittest
from unittest import mock

import numpy as np

from flashrag.dataset.dataset import Dataset
from flashrag.prompt.base_prompt import PromptTemplate
from flashrag.refiner.refiner import AbstractiveRecompRefiner, ExtractiveRefiner

UNTITLED = "Helsinki is the capital of Finland."
TITLED = "Sweden\nStockholm is the capital of Sweden."


class FakeEncoder:
    def __init__(self, **kwargs):
        pass

    def encode(self, texts, is_query=False):
        return np.ones((len(texts), 2))


class Inputs(dict):
    def to(self, device):
        return self


CONFIG = {
    "refiner_name": "extractive",
    "refiner_model_path": "unused",
    "device": "cpu",
    "refiner_topk": 3,
    "refiner_pooling_method": "mean",
    "refiner_encode_max_length": 256,
    "refiner_max_input_length": 512,
    "refiner_max_output_length": 128,
}


class TestUntitledDocuments(unittest.TestCase):
    def dataset(self, contents):
        docs = [{"id": str(i), "contents": c} for i, c in enumerate(contents)]
        ds = Dataset(config={"dataset_name": "x"}, data=[{"id": "1", "question": "What are the capitals?"}])
        ds[0].update_output("retrieval_result", docs)
        return ds, docs

    def extract(self, contents):
        ds, _ = self.dataset(contents)
        with mock.patch("flashrag.refiner.refiner.Encoder", FakeEncoder):
            return ExtractiveRefiner(CONFIG).batch_run(ds)

    def abstract(self, contents):
        ds, _ = self.dataset(contents)
        seen = []

        def tokenize(inputs, **kwargs):
            seen.extend(inputs)
            return Inputs()

        with mock.patch("flashrag.refiner.refiner.AutoTokenizer"), mock.patch(
            "flashrag.refiner.refiner.AutoModelForSeq2SeqLM"
        ):
            refiner = AbstractiveRecompRefiner(CONFIG)
        refiner.tokenizer = mock.Mock(side_effect=tokenize)
        refiner.tokenizer.batch_decode.return_value = ["summary"]
        refiner.batch_run(ds)
        return seen

    def template(self, **kwargs):
        p = PromptTemplate(
            {"framework": "openai", "generator_max_input_len": 1000, "generator_model": "unused"},
            **kwargs,
        )
        return p

    def test_untitled_document_reaches_both_refiners(self):
        self.assertEqual(self.extract([UNTITLED, TITLED]), [UNTITLED + " Stockholm is the capital of Sweden."])
        self.assertEqual(
            self.abstract([UNTITLED, TITLED]),
            ["Question: What are the capitals?\n Document: " + UNTITLED
             + "\nStockholm is the capital of Sweden.\n Summary: "],
        )

    def test_titled_and_empty_body_documents(self):
        self.assertEqual(self.extract([TITLED]), ["Stockholm is the capital of Sweden."])
        self.assertEqual(
            self.abstract(["Only a title\n"]),
            ["Question: What are the capitals?\n Document: \n Summary: "],
        )

    def test_custom_prompt_template_keeps_untitled_document(self):
        _, docs = self.dataset([UNTITLED, TITLED])
        p = self.template(reference_template="{text}\n")
        self.assertEqual(
            p.format_reference(docs),
            UNTITLED + "\nStockholm is the capital of Sweden.\n",
        )

    def test_default_prompt_is_unchanged(self):
        _, docs = self.dataset([UNTITLED, TITLED])
        self.assertEqual(
            self.template().format_reference(docs),
            "Doc 1(Title: " + UNTITLED + ") \nDoc 2(Title: Sweden) Stockholm is the capital of Sweden.\n",
        )


    def test_self_ask_keeps_untitled_document(self):
        from flashrag.pipeline.active_pipeline import SelfAskPipeline

        _, docs = self.dataset([UNTITLED, TITLED])
        pipeline = SelfAskPipeline.__new__(SelfAskPipeline)
        self.assertEqual(
            pipeline.format_reference(docs),
            "Context1: " + UNTITLED + "\nContext2: Stockholm is the capital of Sweden.\n",
        )


if __name__ == "__main__":
    unittest.main()
