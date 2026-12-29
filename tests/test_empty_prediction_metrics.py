import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flashrag.evaluator.metrics import (
    BLEU,
    Rouge_1,
    Rouge_2,
    Rouge_L,
    ZH_Rouge_1,
    ZH_Rouge_2,
    ZH_Rouge_L,
    ZH_Rouge_Score,
)


def build_data(preds, golden_answers):
    return SimpleNamespace(
        pred=preds,
        golden_answers=golden_answers,
        choices=[[] for _ in preds],
    )


class TestRougeMetrics(unittest.TestCase):
    def test_empty_prediction_scores_zero(self):
        data = build_data(
            ["the capital is paris", "", "   "],
            [["the capital is paris"], ["rome"], ["rome"]],
        )

        for metric_class in (Rouge_1, Rouge_2, Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                result, sample_scores = metric_class(
                    {"dataset_name": "nq"}
                ).calculate_metric(data)
                self.assertAlmostEqual(sample_scores[0], 1.0, places=5)
                self.assertEqual(sample_scores[1:], [0.0, 0.0])
                self.assertAlmostEqual(
                    result[metric_class.metric_name], 1 / 3, places=5
                )

    def test_empty_golden_answer_does_not_hide_other_answers(self):
        data = build_data(["rome"], [["", "rome"]])

        result, sample_scores = Rouge_1({"dataset_name": "nq"}).calculate_metric(data)

        self.assertAlmostEqual(sample_scores[0], 1.0, places=5)
        self.assertAlmostEqual(result["rouge-1"], 1.0, places=5)

    def test_period_only_prediction_scores_zero(self):
        data = build_data(
            ["the capital is paris.", "...", " . . "],
            [["the capital is paris."], ["rome"], [" . . "]],
        )

        for metric_class in (Rouge_1, Rouge_2, Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                metric = metric_class({"dataset_name": "nq"})
                result, scores = metric.calculate_metric(data)
                self.assertAlmostEqual(scores[0], 1.0, places=5)
                self.assertEqual(scores[1:], [0.0, 0.0])
                self.assertAlmostEqual(result[metric.metric_name], 1 / 3, places=5)

    def test_period_only_reference_does_not_hide_other_answers(self):
        data = build_data(["new york"], [[".", "new york"]])

        for metric_class in (Rouge_1, Rouge_2, Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                _, scores = metric_class({"dataset_name": "nq"}).calculate_metric(data)
                self.assertAlmostEqual(scores[0], 1.0, places=5)

    def test_zh_empty_prediction_scores_zero(self):
        data = build_data(["北京是中国的首都", ""], [["北京是中国的首都"], ["上海"]])

        for metric_class in (ZH_Rouge_1, ZH_Rouge_2, ZH_Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                _, sample_scores = metric_class(
                    {"dataset_name": "zh"}
                ).calculate_metric(data)
                self.assertAlmostEqual(sample_scores[0], 1.0, places=5)
                self.assertEqual(sample_scores[1], 0.0)

    def test_empty_golden_answer_list_scores_zero_for_rouge(self):
        data = build_data(
            ["the capital is paris", "hallucinated answer"],
            [["the capital is paris"], []],
        )
        for metric_class in (Rouge_1, Rouge_2, Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                result, sample_scores = metric_class(
                    {"dataset_name": "nq"}
                ).calculate_metric(data)
                self.assertAlmostEqual(sample_scores[0], 1.0, places=5)
                self.assertEqual(sample_scores[1], 0.0)
                self.assertAlmostEqual(
                    result[metric_class.metric_name], 0.5, places=5
                )

        zh_data = build_data(
            ["北京是中国的首都", "空参考答案"],
            [["北京是中国的首都"], []],
        )
        for metric_class in (ZH_Rouge_1, ZH_Rouge_2, ZH_Rouge_L):
            with self.subTest(metric=metric_class.metric_name):
                result, sample_scores = metric_class(
                    {"dataset_name": "zh"}
                ).calculate_metric(zh_data)
                self.assertAlmostEqual(sample_scores[0], 1.0, places=5)
                self.assertEqual(sample_scores[1], 0.0)
                self.assertAlmostEqual(
                    result[metric_class.metric_name], 0.5, places=5
                )


class TestChineseRougeCache(unittest.TestCase):
    def setUp(self):
        cache_patch = patch.dict(ZH_Rouge_Score.cached_scores, {}, clear=True)
        cache_patch.start()
        self.addCleanup(cache_patch.stop)
        self.metric = ZH_Rouge_1({"dataset_name": "zh"})

    def test_repeated_prediction_reuses_scores(self):
        pred = "北京是中国的首都"
        answers = [pred, "上海是中国的城市"]
        with patch.object(
            self.metric.scorer, "get_scores", wraps=self.metric.scorer.get_scores
        ) as scorer:
            first = self.metric.calculate_rouge(pred, answers)
            second = self.metric.calculate_rouge(pred, answers)

        self.assertEqual(first, second)
        self.assertEqual(scorer.call_count, len(answers))
        self.assertIs(first, second)
        self.assertIn((pred, tuple(answers)), self.metric.cached_scores)
        self.assertEqual(answers, [pred, "上海是中国的城市"])

    def test_zh_variants_share_cached_scores(self):
        pred = "北京是中国的首都"
        data = build_data([pred], [[pred]])
        calls = []
        for metric_class in (ZH_Rouge_1, ZH_Rouge_2, ZH_Rouge_L):
            metric = metric_class({"dataset_name": "zh"})
            with patch.object(
                metric.scorer, "get_scores", wraps=metric.scorer.get_scores
            ) as scorer:
                _, scores = metric.calculate_metric(data)
            self.assertAlmostEqual(scores[0], 1.0, places=5)
            calls.append(scorer.call_count)

        self.assertEqual(calls, [1, 0, 0])
        self.assertEqual(len(ZH_Rouge_Score.cached_scores), 1)

    def test_different_answers_have_separate_scores(self):
        pred = "北京是中国的首都"
        with patch.object(
            self.metric.scorer, "get_scores", wraps=self.metric.scorer.get_scores
        ) as scorer:
            exact = self.metric.calculate_rouge(pred, [pred])
            different = self.metric.calculate_rouge(pred, ["上海"])

        self.assertNotEqual(exact, different)
        self.assertEqual(scorer.call_count, 2)
        self.assertEqual(len(self.metric.cached_scores), 2)

    def test_single_token_prediction_remains_cached(self):
        with patch.object(
            self.metric.scorer, "get_scores", wraps=self.metric.scorer.get_scores
        ) as scorer:
            first = self.metric.calculate_rouge("Paris", ["Paris"])
            second = self.metric.calculate_rouge("Paris", ["Paris"])

        self.assertIs(first, second)
        self.assertEqual(scorer.call_count, 1)


class TestBleu(unittest.TestCase):
    def test_single_string_reference_matches_singleton_list(self):
        predictions = ["the capital of france is paris", "a train travels west"]
        alternatives = ["a train travels west", "a train travels east"]
        mixed = build_data(predictions, [predictions[0], alternatives])
        listed = build_data(predictions, [[predictions[0]], alternatives])

        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                metric = BLEU({"dataset_name": "nq", "metric_setting": {"bleu_smooth": smooth}})
                result, samples = metric.calculate_metric(mixed)
                self.assertEqual((result, samples), metric.calculate_metric(listed))
                self.assertEqual(samples, [1.0, 1.0])
                self.assertEqual(result["bleu"], 1.0)

    def test_empty_prediction_scores_zero(self):
        data = build_data(
            ["the capital of france is paris", ""],
            [["the capital of france is paris"], ["rome"]],
        )

        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                config = {"dataset_name": "nq", "metric_setting": {"bleu_smooth": smooth}}
                result, sample_scores = BLEU(config).calculate_metric(data)
                self.assertAlmostEqual(sample_scores[0], 1.0)
                self.assertEqual(sample_scores[1], 0.0)
                # 6 predicted tokens against 7 reference tokens over the corpus
                self.assertAlmostEqual(result["bleu"], math.exp(1 - 7 / 6))

    def test_empty_reference_scores_zero(self):
        data = build_data(["", "hallucinated answer"], [[""], [""]])

        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                config = {
                    "dataset_name": "nq",
                    "metric_setting": {"bleu_smooth": smooth},
                }
                result, sample_scores = BLEU(config).calculate_metric(data)
                self.assertEqual(sample_scores, [0.0, 0.0])
                self.assertEqual(result["bleu"], 0.0)

    def test_empty_reference_list_scores_zero(self):
        data = build_data(
            ["the capital of france is paris", "hallucinated answer"],
            [["the capital of france is paris"], []],
        )

        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                config = {
                    "dataset_name": "nq",
                    "metric_setting": {"bleu_smooth": smooth},
                }
                result, sample_scores = BLEU(config).calculate_metric(data)
                self.assertAlmostEqual(sample_scores[0], 1.0)
                self.assertEqual(sample_scores[1], 0.0)
                self.assertGreater(result["bleu"], 0.0)


if __name__ == "__main__":
    unittest.main()
