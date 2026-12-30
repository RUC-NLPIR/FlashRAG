import math
import unittest
from types import SimpleNamespace

from flashrag.evaluator.metrics import LLMJudge


class FakePipeline:
    def __init__(self, ratings):
        self.ratings = ratings
        self.prompts = None

    def __call__(self, prompts, max_new_tokens, batch_size):
        self.prompts = prompts
        assert max_new_tokens == 100
        assert batch_size == 8
        return [
            {"generated_text": f"Feedback:::\nTotal rating: {rating}"}
            for rating in self.ratings
        ]


class TestLLMJudge(unittest.TestCase):
    def test_extract_judge_score_as_instance_method(self):
        judge = LLMJudge.__new__(LLMJudge)

        score = judge.extract_judge_score(
            "Feedback:::\nTotal rating: 7.5\nAdditional feedback"
        )

        self.assertEqual(score, 7.5)

    def test_calculate_metric_normalizes_scores_to_zero_one_range(self):
        judge = LLMJudge.__new__(LLMJudge)
        judge.llm_pipeline = FakePipeline([0, 7.5, 10])
        data = SimpleNamespace(
            question=["q0", "q1", "q2"],
            pred=["a0", "a1", "a2"],
        )

        metric, sample_scores = judge.calculate_metric(data)

        self.assertEqual(sample_scores, [0.0, 0.75, 1.0])
        self.assertAlmostEqual(metric["llm_judge_score"], 7 / 12)
        self.assertEqual(len(judge.llm_pipeline.prompts), 3)
        self.assertIn("Question: q1", judge.llm_pipeline.prompts[1])
        self.assertIn("Answer: a1", judge.llm_pipeline.prompts[1])

    def test_extract_judge_score_returns_nan_without_a_rating(self):
        for reply in [
            "I cannot rate this answer.",
            "Feedback:::\nTotal rating: N/A",
            "I cannot give a rating on a 0 to 10 scale.",
            "Total rating: N/A\nThe answer cited 3 sources.",
            "Total rating: not rated (scale 0-10)",
            "",
        ]:
            with self.subTest(reply=reply):
                self.assertTrue(math.isnan(LLMJudge.extract_judge_score(reply)))

    def test_extract_judge_score_returns_nan_outside_the_scale(self):
        for reply in [
            "Total rating: 85",
            "Total rating: 12/10",
            "Total rating: -3",
            "Total rating: −3",
            "Total rating: 1e2",
            "Total rating: 8.2.3",
            "Total rating: 2e",
        ]:
            with self.subTest(reply=reply):
                self.assertTrue(math.isnan(LLMJudge.extract_judge_score(reply)))

    def test_extract_judge_score_keeps_scale_endpoints(self):
        self.assertEqual(LLMJudge.extract_judge_score("Total rating: 0"), 0.0)
        self.assertEqual(LLMJudge.extract_judge_score("Total rating: 10"), 10.0)
        self.assertEqual(LLMJudge.extract_judge_score("Total rating: 8/10"), 8.0)

    def test_extract_judge_score_reads_complete_decimal(self):
        for reply, expected in [
            ("Total rating: .5", 0.5),
            ("Total rating: 1e-1", 0.1),
            ("Total rating: **7.5**", 7.5),
            ("Total rating: 7.5. Additional feedback.", 7.5),
            ("7.5", 7.5),
            ("Total rating: 8/10", 8.0),
        ]:
            with self.subTest(reply=reply):
                self.assertAlmostEqual(LLMJudge.extract_judge_score(reply), expected)

    def test_calculate_metric_excludes_refusals_containing_numbers(self):
        judge = LLMJudge.__new__(LLMJudge)
        judge.llm_pipeline = FakePipeline([8, "N/A (scale 0-10)", ".5"])
        data = SimpleNamespace(
            question=["q0", "q1", "q2"], pred=["a0", "a1", "a2"]
        )

        with self.assertWarnsRegex(UserWarning, "1 of 3 judge replies"):
            metric, sample_scores = judge.calculate_metric(data)

        self.assertEqual(sample_scores[0], 0.8)
        self.assertTrue(math.isnan(sample_scores[1]))
        self.assertEqual(sample_scores[2], 0.05)
        self.assertAlmostEqual(metric["llm_judge_score"], 0.425)

    def test_calculate_metric_leaves_judge_failures_out_of_the_mean(self):
        judge = LLMJudge.__new__(LLMJudge)
        judge.llm_pipeline = FakePipeline([8, "no idea", 85])
        data = SimpleNamespace(
            question=["q0", "q1", "q2"],
            pred=["a0", "a1", "a2"],
        )

        with self.assertWarnsRegex(UserWarning, "2 of 3 judge replies"):
            metric, sample_scores = judge.calculate_metric(data)

        self.assertEqual(sample_scores[0], 0.8)
        self.assertTrue(math.isnan(sample_scores[1]))
        self.assertTrue(math.isnan(sample_scores[2]))
        self.assertAlmostEqual(metric["llm_judge_score"], 0.8)

    def test_calculate_metric_is_nan_when_every_reply_fails(self):
        judge = LLMJudge.__new__(LLMJudge)
        judge.llm_pipeline = FakePipeline(["N/A", "N/A"])
        data = SimpleNamespace(question=["q0", "q1"], pred=["a0", "a1"])

        with self.assertWarns(UserWarning):
            metric, _ = judge.calculate_metric(data)

        self.assertTrue(math.isnan(metric["llm_judge_score"]))


if __name__ == "__main__":
    unittest.main()
