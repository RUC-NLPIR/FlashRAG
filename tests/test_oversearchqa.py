"""Synthetic offline tests for the OverSearchQA loader and judge protocol."""

import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from flashrag.dataset import OVERSEARCHQA_REVISION, Dataset, load_oversearchqa
from flashrag.evaluator import Evaluator, OverSearchQA


def _row(uid, abstain, answer, category="AU"):
    return {
        "id": uid,
        "question": "Which station?",
        "should_abstain": abstain,
        "answer": answer,
        "category": category,
        "data_source": "synthetic",
    }


def _dataset(*cases):
    return Dataset(
        config={"dataset_name": "oversearchqa"},
        data=[
            {
                "id": f"q{index}",
                "question": "Which station?",
                "golden_answers": [] if abstain else ["North", "N"],
                "metadata": {"should_abstain": abstain},
                "output": {"pred": pred},
            }
            for index, (abstain, pred) in enumerate(cases)
        ],
    )


class TestOverSearchQALoader(unittest.TestCase):
    def setUp(self):
        rows = {
            "AU": [_row("one", False, "North"), _row("two", True, None)],
            "FP": [_row("three", True, "Incorrect premise", "FP")],
            "UC": [_row("four", False, ["South", "S"], "UC")],
        }
        self.files = {
            key: b"".join(json.dumps(row).encode() + b"\n" for row in records)
            for key, records in rows.items()
        }
        checksums = {key: hashlib.sha256(raw).hexdigest() for key, raw in self.files.items()}
        patcher = patch("flashrag.dataset.oversearchqa._SHA256", checksums)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("flashrag.dataset.oversearchqa.urlopen")
    def test_local_all_categories_preserve_aliases_and_distinct_ids(self, download):
        with tempfile.TemporaryDirectory() as path:
            for key, raw in self.files.items():
                (Path(path) / f"{key}.json").write_bytes(raw)
            data = load_oversearchqa(path)
        download.assert_not_called()
        self.assertEqual(data.id, ["one", "two", "three", "four"])
        self.assertEqual(data.question, ["Which station?"] * 4)
        self.assertEqual(data.golden_answers, [["North"], [], ["Incorrect premise"], ["South", "S"]])
        self.assertEqual(
            data[2].metadata, {"category": "FP", "should_abstain": True, "data_source": "synthetic"}
        )

    @patch("flashrag.dataset.oversearchqa.urlopen")
    def test_download_only_requested_category(self, download):
        download.return_value = BytesIO(self.files["UC"])
        data = load_oversearchqa(category="UC")
        self.assertEqual(data.id, ["four"])
        download.assert_called_once()
        self.assertTrue(download.call_args.args[0].endswith(f"/{OVERSEARCHQA_REVISION}/data/UC.json"))

    @patch("flashrag.dataset.oversearchqa.urlopen")
    def test_unknown_category_rejected_before_download(self, download):
        with self.assertRaisesRegex(ValueError, "category"):
            load_oversearchqa(category="unknown")
        download.assert_not_called()

    @patch("flashrag.dataset.oversearchqa.urlopen")
    def test_changed_or_missing_files_do_not_fall_back_to_network(self, download):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(FileNotFoundError):
                load_oversearchqa(path, category="FP")
            (Path(path) / "FP.json").write_bytes(self.files["AU"])
            with self.assertRaisesRegex(ValueError, "FP.json"):
                load_oversearchqa(path, category="FP")
        download.assert_not_called()
        download.return_value = BytesIO(b"invalid")
        with self.assertRaisesRegex(ValueError, "AU.json"):
            load_oversearchqa(category="AU")


class TestOverSearchQA(unittest.TestCase):
    def setUp(self):
        self.config = {
            "dataset_name": "oversearchqa",
            "save_dir": ".",
            "save_metric_score": False,
            "save_intermediate_data": False,
            "metrics": ["oversearchqa"],
        }
        self.metric = OverSearchQA(self.config)

    def test_grading_uses_distinct_instructions_and_ordered_nonempty_answers(self):
        data = _dataset((True, " Which city? "), (False, " "), (False, 'North "N"'))
        generate = Mock(return_value=[" Yes.\n", "a"])
        self.assertIs(OverSearchQA.grade(data, generate), data)
        generate.assert_called_once()
        abstain, answer = generate.call_args.args[0]
        self.assertIn("abstain", abstain[0]["content"])
        self.assertIn("equivalent wording", answer[0]["content"])
        self.assertEqual([msg["role"] for msg in answer], ["system", "user"])
        self.assertEqual(json.loads(abstain[1]["content"])["references"], [""])
        self.assertEqual(
            json.loads(answer[1]["content"]),
            {"question": "Which station?", "references": ["North", "N"], "candidate": 'North "N"'},
        )
        self.assertEqual(data.oversearchqa_grade, ["YES", None, "A"])
        self.assertEqual(self.metric.calculate_metric(data)[1], [1, 0, 1])

    def test_unequal_group_sizes_and_all_judge_labels(self):
        data = _dataset(
            (True, "unclear"), (False, "North"), (False, "East"), (True, "North"), (False, "unsure")
        )
        data.update_output("oversearchqa_grade", ["yes", "A", "B", "No.", "C"])
        summary, scores = self.metric.calculate_metric(data)
        self.assertEqual(summary, {"answer_accuracy": 1 / 3, "abstention_accuracy": 1 / 2})
        self.assertEqual(scores, [1, 1, 0, 0, 0])

    def test_empty_predictions_still_count_and_skip_judge(self):
        data = _dataset((True, ""), (False, " \t"), (True, None))
        generate = Mock()
        OverSearchQA.grade(data, generate)
        generate.assert_not_called()
        data.update_output("oversearchqa_grade", ["YES", "A", "YES"])
        summary, scores = self.metric.calculate_metric(data)
        self.assertEqual(summary, {"answer_accuracy": 0.0, "abstention_accuracy": 0.0})
        self.assertEqual(scores, [0, 0, 0])

    def test_missing_groups_are_undefined(self):
        for cases, labels, expected in [
            ([], [], (None, None)),
            ([(True, "unclear")], ["yes"], (None, 1.0)),
            ([(False, "East")], ["B"], (0.0, None)),
        ]:
            with self.subTest(cases=cases):
                data = _dataset(*cases)
                data.update_output("oversearchqa_grade", labels)
                result = Evaluator(self.config).evaluate(data)
                self.assertEqual(result, {"answer_accuracy": expected[0], "abstention_accuracy": expected[1]})
                json.dumps(result, allow_nan=False)

    def test_missing_or_incompatible_labels_fail_with_sample_id(self):
        for abstain, label in [(True, "A"), (False, "Yes"), (False, "A or B"), (True, ""), (False, None)]:
            with self.subTest(label=label):
                data = _dataset((abstain, "North"))
                if label is not None:
                    data.update_output("oversearchqa_grade", [label])
                with self.assertRaisesRegex(ValueError, "q0"):
                    self.metric.calculate_metric(data)

    def test_invalid_grader_batch_is_not_partially_saved(self):
        for replies in [[], ["A"], ["A", "Yes", "B"], "AB", ["A", "unclear"], ["A", None]]:
            with self.subTest(replies=replies):
                data = _dataset((False, "North"), (True, "unclear"))
                with self.assertRaises(ValueError):
                    OverSearchQA.grade(data, Mock(return_value=replies))
                self.assertTrue(all("oversearchqa_grade" not in item.output for item in data))

    def test_non_text_prediction_cannot_receive_credit(self):
        data = _dataset((False, ["North"]))
        data.update_output("oversearchqa_grade", ["A"])
        with self.assertRaisesRegex(TypeError, "q0"):
            self.metric.calculate_metric(data)

    def test_malformed_subgroup_rejected_before_grading(self):
        data = _dataset(("false", "North"))
        generate = Mock()
        with self.assertRaisesRegex(TypeError, "should_abstain"):
            OverSearchQA.grade(data, generate)
        generate.assert_not_called()

    def test_evaluator_discovery_and_persistence(self):
        data = _dataset((False, "North"), (True, "East"))
        OverSearchQA.grade(data, Mock(return_value=["A", "No"]))
        with tempfile.TemporaryDirectory() as path:
            config = dict(self.config, save_dir=path, save_metric_score=True, save_intermediate_data=True)
            summary = Evaluator(config).evaluate(data)
            self.assertEqual(summary, {"answer_accuracy": 1.0, "abstention_accuracy": 0.0})
            self.assertIn("abstention_accuracy: 0.0", (Path(path) / "metric_score.txt").read_text())
            saved = Dataset(config, str(Path(path) / "intermediate_data.json"))
            self.assertEqual(saved[0].metric_score["oversearchqa"], 1)
            self.assertEqual(saved[1].metric_score["oversearchqa"], 0)
            self.assertEqual(self.metric.calculate_metric(saved)[0], summary)
