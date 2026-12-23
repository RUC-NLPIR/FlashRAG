import unittest
from unittest import mock

from flashrag.refiner.refiner import ExtractiveRefiner


class TestExtractiveRefinerInstruction(unittest.TestCase):
    def config(self, **overrides):
        config = {
            "refiner_name": "extractive",
            "refiner_model_path": "BAAI/bge-base-en-v1.5",
            "device": "cpu",
            "refiner_topk": 3,
            "refiner_pooling_method": "mean",
            "refiner_encode_max_length": 256,
            "instruction": "query: ",
        }
        config.update(overrides)
        return config

    def build(self, config):
        with mock.patch("flashrag.refiner.refiner.Encoder") as encoder:
            ExtractiveRefiner(config)
        return encoder.call_args

    def test_configured_instruction_is_passed_to_encoder(self):
        args = self.build(self.config())
        self.assertEqual(args.kwargs["instruction"], "query: ")

    def test_instruction_is_none_when_config_does_not_define_it(self):
        config = self.config()
        config.pop("instruction")
        args = self.build(config)
        self.assertIsNone(args.kwargs["instruction"])

    def test_none_instruction_is_preserved(self):
        args = self.build(self.config(instruction=None))
        self.assertIsNone(args.kwargs["instruction"])


if __name__ == "__main__":
    unittest.main()
