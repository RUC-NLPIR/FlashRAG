import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from flashrag.judger.judger import SKRJudger


class TestSKRJudgerConfig(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.training_data_path = Path(self.directory.name) / "skr_training.json"
        training_data = [
            {"question": f"question {idx}", "judgement": "ir_better" if idx % 2 else "ir_worse"}
            for idx in range(6)
        ]
        self.training_data_path.write_text(json.dumps(training_data), encoding="utf-8")
        self.encoded_batches = []

    def judger(self, **judger_config):
        def encode(judger, contents):
            self.encoded_batches.append(len(contents))
            return np.random.RandomState(0).rand(len(contents), 4).astype(np.float32)

        config = {
            "judger_name": "skr",
            "device": "cpu",
            "judger_config": {
                "model_path": "unused",
                "training_data_path": str(self.training_data_path),
                **judger_config,
            },
        }
        with patch("flashrag.judger.judger.load_model", return_value=(None, None)), patch.object(
            SKRJudger, "encode", encode
        ):
            judger = SKRJudger(config)
            self.encoded_batches.clear()
            judger.judge([f"query {idx}" for idx in range(5)])
        return judger

    def test_batch_size_and_max_length_are_read_from_judger_config(self):
        judger = self.judger(batch_size=2, max_length=32)

        self.assertEqual(judger.batch_size, 2)
        self.assertEqual(judger.max_length, 32)
        self.assertEqual(self.encoded_batches, [2, 2, 1])

    def test_defaults_are_used_when_not_configured(self):
        judger = self.judger()

        self.assertEqual(judger.batch_size, 64)
        self.assertEqual(judger.max_length, 128)
        self.assertEqual(self.encoded_batches, [5])


if __name__ == "__main__":
    unittest.main()
