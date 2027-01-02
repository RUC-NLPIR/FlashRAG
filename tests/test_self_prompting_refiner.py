import unittest
from unittest import mock

from flashrag.dataset import Dataset, Item
from flashrag.pipeline import SequentialPipeline
from flashrag.prompt import PromptTemplate
from flashrag.utils import get_refiner


class TestSelfPromptingRefiner(unittest.TestCase):
    def setUp(self):
        self.config = {
            "refiner_name": "self-prompting",
            "refiner_model_path": None,
            "device": "cpu",
            "framework": "openai",
            "generator_max_input_len": 1024,
            "use_fid": False,
            "metrics": [],
            "save_dir": None,
            "save_metric_score": False,
            "save_intermediate_data": False,
            "save_retrieval_cache": False,
        }
        self.template = PromptTemplate(self.config, reference_template="{title} - {text}\n")
        self.template.tokenizer = mock.Mock()
        self.template.tokenizer.encode.side_effect = str.split
        self.generator = mock.Mock()
        self.docs = [{"contents": "A\none"}, {"contents": "B\ntwo"}, {"contents": "C\nthree"}]

    def test_mixed_batch_and_separate_answer_prompt(self):
        docs = [self.docs, [], self.docs[:1], self.docs[:2], self.docs]
        data = Dataset(config=self.config, data=[{"question": f"Q{i}?"} for i in range(len(docs))])
        retriever = mock.Mock()
        retriever.batch_search.return_value = docs, [[1.0] * len(row) for row in docs]
        answers = ["a", "b", "c", "d", "e"]
        self.generator.generate.side_effect = [
            [" [[YES]]\n", "[[NO]]", "[[NO]]"],
            ["[[YES]]"],
            answers,
        ]
        pipeline = SequentialPipeline(self.config, self.template, retriever, self.generator)
        result = pipeline.run(data, do_eval=False)

        first, second, final = self.generator.generate.call_args_list
        self.assertEqual(first.kwargs, {"max_tokens": 8})
        first_prompts = [messages[0]["content"] for messages in first.args[0]]
        self.assertEqual(len(first_prompts), 3)
        for prompt in first_prompts:
            self.assertIn("A - one", prompt)
            self.assertNotIn("B - two", prompt)
        (second_prompt,) = [messages[0]["content"] for messages in second.args[0]]
        self.assertIn("Q4?", second_prompt)
        self.assertIn("A - one\nB - two", second_prompt)
        self.assertNotIn("C - three", second_prompt)
        selected = [self.docs[:1], [], self.docs[:1], self.docs[:2], self.docs[:2]]
        self.assertEqual(result.refine_result, [self.template.format_reference(row) for row in selected])
        self.assertEqual(result.self_prompting_checks, [[" [[YES]]\n"], [], [], ["[[NO]]"], ["[[NO]]", "[[YES]]"]])
        prompts = [self.template.get_string(question=q, retrieval_result=r) for q, r in zip(data.question, selected)]
        self.assertEqual(final, mock.call(prompts))
        self.assertEqual(result.pred, answers)
        self.assertEqual(result.retrieval_result, docs)

    def test_unexpected_replies_keep_reading_until_full_context(self):
        refiner = get_refiner(self.config, generator=self.generator, prompt_template=self.template)
        item = Item({"question": "Q?", "retrieval_result": self.docs})
        self.generator.generate.side_effect = [["[[YES]] probably"], ["yes"]]
        self.assertEqual(refiner.run(item), self.template.format_reference(self.docs))
        self.assertEqual(self.generator.generate.call_count, 2)

    def test_no_checks_without_a_choice(self):
        with mock.patch(
            "flashrag.utils.get_generator", return_value=self.generator
        ) as load_generator, mock.patch("flashrag.utils.utils.AutoConfig.from_pretrained") as load_config:
            refiner = get_refiner(self.config)
        load_generator.assert_called_once_with(self.config)
        load_config.assert_not_called()
        self.assertEqual(refiner.batch_run([]), [])
        self.assertEqual(refiner.run(Item({"retrieval_result": []})), "")
        self.assertIn("untitled", refiner.run(Item({"retrieval_result": [{"contents": "untitled"}]})))
        self.generator.generate.assert_not_called()

    def test_missing_reply_cannot_shift_decisions_to_other_questions(self):
        refiner = get_refiner(self.config, generator=self.generator, prompt_template=self.template)
        items = [Item({"question": q, "retrieval_result": self.docs}) for q in ["Q1?", "Q2?"]]
        self.generator.generate.return_value = ["[[YES]]"]
        with self.assertRaisesRegex(ValueError, "one reply"):
            refiner.batch_run(items)

    def test_fid_cannot_use_a_formatted_reference(self):
        self.config["use_fid"] = True
        with self.assertRaisesRegex(ValueError, "use_fid"):
            get_refiner(self.config, generator=self.generator)
