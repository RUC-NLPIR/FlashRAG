import unittest
from unittest.mock import patch

from flashrag.pipeline import AdaptivePipeline


class FakePromptTemplate:
    def __init__(self, config, system_prompt="", user_prompt="", **kwargs):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt


class TestAdaptivePipeline(unittest.TestCase):
    @patch("flashrag.pipeline.active_pipeline.PromptTemplate", FakePromptTemplate)
    @patch("flashrag.pipeline.pipeline.PromptTemplate", FakePromptTemplate)
    @patch("flashrag.pipeline.pipeline.get_judger")
    @patch("flashrag.pipeline.pipeline.Evaluator")
    def build_pipeline(self, *_, **kwargs):
        config = {
            "device": "cpu",
            "framework": "hf",
            "save_retrieval_cache": False,
            "use_fid": False,
            "refiner_name": None,
        }
        return AdaptivePipeline(config, retriever=object(), generator=object(), **kwargs)

    def test_custom_norag_template_is_used(self):
        template = FakePromptTemplate(None, user_prompt="custom: {question}")

        pipeline = self.build_pipeline(norag_template=template)

        self.assertIs(pipeline.norag_pipeline.prompt_template, template)

    def test_default_norag_template(self):
        pipeline = self.build_pipeline()

        self.assertEqual(pipeline.norag_pipeline.prompt_template.user_prompt, "Question: {question}")


if __name__ == "__main__":
    unittest.main()
