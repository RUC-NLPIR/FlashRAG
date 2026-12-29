import unittest

from flashrag.dataset import Dataset, Item
from flashrag.evaluator.metrics import GAOKAOMM_Accuracy
from flashrag.utils import gaokaomm_pred_parse


def make_dataset(samples):
    items = []
    for index, (question_type, golden_answers, model_output) in enumerate(samples):
        item = Item(
            {
                "id": str(index),
                "question": f"Question {index}",
                "golden_answers": golden_answers,
                "question_type": question_type,
                "subject": "Physics",
            }
        )
        item.update_output("pred", model_output)
        items.append(item)
    return Dataset(config={"dataset_name": "gaokao_mm"}, data=items)


class TestGAOKAOMMAccuracy(unittest.TestCase):
    def setUp(self):
        self.metric = GAOKAOMM_Accuracy({"dataset_name": "gaokao_mm"})

    def score(self, samples):
        dataset = gaokaomm_pred_parse(make_dataset(samples))
        return self.metric.calculate_metric(dataset)

    def test_unparsable_multiple_choice_answer_scores_zero(self):
        metric_dict, scores = self.score(
            [
                ("multiple_choice", ["A", "C"], "【解析】不确定。<eoe>\n【答案】 <eoa>"),
                ("multiple_choice", ["B", "D"], "I cannot answer this question."),
            ]
        )

        self.assertEqual(scores, [0.0, 0.0])
        self.assertEqual(metric_dict["avg_score"], 0.0)

    def test_multiple_choice_scoring(self):
        _, scores = self.score(
            [
                ("multiple_choice", ["A", "C"], "【答案】 AC <eoa>"),
                ("multiple_choice", ["A", "C"], "【答案】 A <eoa>"),
                ("multiple_choice", ["A", "C"], "【答案】 AB <eoa>"),
            ]
        )

        self.assertEqual(scores, [1.0, 0.5, 0.0])

    def test_multiple_choice_partial_credit_for_non_adjacent_subset(self):
        # A correct subset earns partial credit even when its letters are not
        # adjacent in the golden answer.
        _, scores = self.score(
            [
                ("multiple_choice", ["A", "B", "C"], "【答案】 AC <eoa>"),
                ("multiple_choice", ["A", "B", "D"], "【答案】 BD <eoa>"),
                ("multiple_choice", ["A", "B", "C"], "【答案】 AD <eoa>"),
            ]
        )

        self.assertEqual(scores, [0.5, 0.5, 0.0])

    def test_answer_marker_at_start_is_parsed(self):
        # Whitespace is stripped before the marker is located, so an answer
        # block that opens the output sits at index 0. Letters after that
        # marker still have to be read when later text pushes them out of
        # the last-10-character fallback.
        _, scores = self.score(
            [
                (
                    "multiple_choice",
                    ["B", "D"],
                    "【答案】 BD <eoa>\nThe two right options are listed above.",
                )
            ]
        )

        self.assertEqual(scores, [1.0])

    def test_answer_block_ends_at_eoa(self):
        outputs = [
            "【答案】 B <eoa>\nA is incorrect.",
            "【答案】\nBD <eoa>\nA and C are incorrect.",
            "【解析】 A or B <eoe>\n【答案】 <eoa>\nB was a guess.",
        ]
        dataset = make_dataset(
            [
                ("single_choice", ["B"], outputs[0]),
                ("multiple_choice", ["B", "D"], outputs[1]),
                ("single_choice", ["B"], outputs[2]),
            ]
        )
        gaokaomm_pred_parse(dataset)

        self.assertEqual(dataset.pred, ["B", "BD", ""])
        self.assertEqual(dataset.raw_pred, outputs)
        _, scores = self.metric.calculate_metric(dataset)
        self.assertEqual(scores, [1.0, 1.0, 0.0])

    def test_answer_without_complete_block_keeps_fallback(self):
        _, scores = self.score(
            [
                ("single_choice", ["C"], "A or B? I choose C"),
                ("multiple_choice", ["A", "D"], "【答案】 AD"),
                ("multiple_choice", ["B", "C"], "Final choices: BC"),
            ]
        )
        self.assertEqual(scores, [1.0, 1.0, 1.0])

    def test_single_choice_scoring(self):
        _, scores = self.score(
            [
                ("single_choice", ["B"], "【答案】 B <eoa>"),
                ("single_choice", ["B"], "【答案】 C <eoa>"),
                ("single_choice", ["B"], "no idea"),
            ]
        )

        self.assertEqual(scores, [1.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
