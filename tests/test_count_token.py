import os
import tempfile
import unittest
from unittest.mock import patch

from flashrag.dataset import Dataset, Item
from flashrag.evaluator import Evaluator


class WordTokenizer:
    """One token per word. Like tiktoken, it refuses special tokens unless told otherwise."""

    special_token = "<|endoftext|>"

    def encode(self, text, allowed_special=(), disallowed_special="all"):
        if not isinstance(text, str):
            raise TypeError("expected string or buffer")
        if self.special_token in allowed_special:
            text = text.replace(self.special_token, " special ")
        elif self.special_token in text and disallowed_special == "all":
            raise ValueError("disallowed special token")
        return text.replace(self.special_token, " <| endoftext |> ").split()

    def tokenize(self, text):
        return self.encode(text, disallowed_special=())


def words(count):
    return " ".join(["word"] * count)


def chat(system, user):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


class TestCountToken(unittest.TestCase):
    def evaluate(self, prompts, tokenizer_name=None):
        """Run the evaluator and return the result, the score per item and the saved file."""
        items = []
        for prompt in prompts:
            item = Item({"id": "0", "question": "q", "golden_answers": ["a"]})
            item.update_output("prompt", prompt)
            items.append(item)

        with tempfile.TemporaryDirectory() as save_dir, patch(
            "tiktoken.encoding_for_model", return_value=WordTokenizer()
        ), patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=WordTokenizer()
        ):
            config = {
                "dataset_name": "nq",
                "save_dir": save_dir,
                "save_metric_score": True,
                "save_intermediate_data": False,
                "metrics": ["input_tokens"],
                "metric_setting": {"tokenizer_name": tokenizer_name},
            }
            result = Evaluator(config).evaluate(Dataset(config=config, data=items))
            with open(os.path.join(save_dir, "metric_score.txt"), encoding="utf-8") as f:
                saved = f.read()

        scores = [item.metric_score.get("input_tokens") for item in items]
        return result, scores, saved

    def test_chat_messages(self):
        prompts = [chat(words(30), words(10)), chat(words(50), words(10))]

        for tokenizer_name in (None, "local-model"):
            with self.subTest(tokenizer_name=tokenizer_name):
                result, scores, saved = self.evaluate(prompts, tokenizer_name)

                self.assertEqual(scores, [40, 60])
                self.assertEqual(result, {"avg_input_tokens": 50})
                self.assertEqual(saved, "avg_input_tokens: 50.0\n")

    def test_text_prompts(self):
        _, scores, _ = self.evaluate([words(3), ""])

        self.assertEqual(scores, [3, 0])

    def test_fid_prompts(self):
        _, scores, _ = self.evaluate([[words(3), words(4)]])

        self.assertEqual(scores, [7])

    def test_images_are_not_counted(self):
        content = [
            {"type": "image", "image": object()},
            {"type": "text", "text": words(5)},
        ]
        _, scores, _ = self.evaluate([chat(None, content)])

        self.assertEqual(scores, [5])

    def test_completion_prompt_with_previous_generation(self):
        _, scores, _ = self.evaluate([f"{words(4)}<|endoftext|>{words(2)}"])

        self.assertEqual(scores, [7])


if __name__ == "__main__":
    unittest.main()
