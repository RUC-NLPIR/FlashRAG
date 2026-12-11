import math
import unittest
from types import SimpleNamespace

from flashrag.evaluator._bleu import compute_bleu
from flashrag.evaluator.metrics import BLEU


def build_data(preds, golden_answers):
    return SimpleNamespace(
        pred=preds,
        golden_answers=golden_answers,
        choices=[[] for _ in preds],
    )


SHORT_REF = ["red"]
LONG_REF = "the bridge opens at noon".split()


class TestMultiReferenceBrevityPenalty(unittest.TestCase):
    def test_unrelated_short_reference_keeps_brevity_penalty(self):
        hypothesis = "the bridge opens at".split()

        single = compute_bleu([[LONG_REF]], [hypothesis])
        multi = compute_bleu([[SHORT_REF, LONG_REF]], [hypothesis])

        self.assertAlmostEqual(single[0], math.exp(1 - 5 / 4))
        self.assertAlmostEqual(multi[0], single[0])
        self.assertEqual(multi[5], 5)

    def test_closest_reference_length_is_used(self):
        hypothesis = LONG_REF

        bleu, _, _, ratio, _, reference_length = compute_bleu(
            [[SHORT_REF, LONG_REF]], [hypothesis]
        )

        self.assertEqual(reference_length, 5)
        self.assertAlmostEqual(ratio, 1.0)
        self.assertAlmostEqual(bleu, 1.0)

    def test_tie_prefers_shorter_reference(self):
        # Hypothesis length 3 is equally far from both reference lengths (1 and 5),
        # so the shorter one wins, as in sacrebleu and nltk.
        hypothesis = "the bridge opens".split()

        _, _, _, _, _, reference_length = compute_bleu(
            [[SHORT_REF, LONG_REF]], [hypothesis]
        )

        self.assertEqual(reference_length, 1)

    def test_single_reference_is_unchanged(self):
        hypothesis = "the bridge opens".split()

        bleu, _, bp, _, _, reference_length = compute_bleu(
            [[LONG_REF]], [hypothesis]
        )

        self.assertEqual(reference_length, 5)
        self.assertAlmostEqual(bp, math.exp(1 - 5 / 3))
        self.assertAlmostEqual(bleu, 0.0)

    def test_corpus_uses_closest_reference_per_segment(self):
        second_ref = "a b c d e f".split()
        hypotheses = ["the bridge opens at".split(), second_ref]

        _, _, bp, _, translation_length, reference_length = compute_bleu(
            [[SHORT_REF, LONG_REF], [second_ref]], hypotheses
        )

        self.assertEqual(translation_length, 10)
        self.assertEqual(reference_length, 11)
        self.assertAlmostEqual(bp, math.exp(1 - 11 / 10))

    def test_empty_reference_does_not_hide_other_references(self):
        _, _, bp, _, _, reference_length = compute_bleu(
            [[[], ["rome"]]], [["rome"]]
        )
        self.assertEqual(reference_length, 1)
        self.assertAlmostEqual(bp, 1.0)

    def test_metric_uses_closest_golden_answer(self):
        data = build_data(
            ["the bridge opens at"], [["red", "the bridge opens at noon"]]
        )

        result, sample_scores = BLEU(
            {"dataset_name": "nq", "metric_setting": {}}
        ).calculate_metric(data)

        self.assertAlmostEqual(sample_scores[0], math.exp(1 - 5 / 4))
        self.assertAlmostEqual(result["bleu"], math.exp(1 - 5 / 4))


if __name__ == "__main__":
    unittest.main()
