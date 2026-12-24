import unittest

import torch

try:
    from flashrag.pipeline.replug_utils import REPLUGLogitsProcessor
except ImportError:  # replug_utils currently needs transformers < 5
    REPLUGLogitsProcessor = None


def paper_mixture(doc_scores, logits):
    """REPLUG (Shi et al., 2023, Sec. 3.2): sum_d softmax_d(s)_d * softmax(logits_d)."""
    weights = torch.softmax(doc_scores, dim=0)
    return (weights[:, None] * torch.softmax(logits, dim=-1)).sum(dim=0)


@unittest.skipIf(REPLUGLogitsProcessor is None, "flashrag.pipeline.replug_utils could not be imported")
class TestREPLUGLogitsProcessor(unittest.TestCase):
    def mixed(self, doc_scores, logits):
        out = REPLUGLogitsProcessor(doc_scores.clone())(None, logits.clone())
        self.assertEqual(out.shape, logits.shape)
        for row in out[1:]:
            self.assertTrue(torch.equal(row, out[0]))
        return torch.softmax(out[0], dim=-1)

    def test_equal_scores_mix_probabilities_not_logits(self):
        # With equal weights the mixture of probabilities picks token 0, while
        # averaging the logits would pick token 1, which neither document ranks first.
        logits = torch.tensor([[10.0, 5.0, 0.0], [-10.0, 5.0, 8.0]])
        probs = self.mixed(torch.tensor([1.0, 1.0]), logits)
        torch.testing.assert_close(probs, torch.tensor([0.4966, 0.0271, 0.4763]), atol=1e-4, rtol=0)
        self.assertEqual(int(probs.argmax()), 0)

    def test_document_weights_are_a_softmax_of_the_scores(self):
        doc_scores = torch.tensor([2.0, 1.0])
        logits = torch.tensor([[4.0, 0.0, 3.5], [0.0, 0.0, 6.0]])
        torch.testing.assert_close(self.mixed(doc_scores, logits), paper_mixture(doc_scores, logits), atol=1e-6, rtol=0)

    def test_scores_of_mixed_sign(self):
        # Dot-product retrieval scores can be negative; dividing by their sum is undefined here.
        doc_scores = torch.tensor([0.6, -0.6])
        logits = torch.tensor([[2.0, 0.0, 1.0], [0.0, 3.0, 1.0]])
        probs = self.mixed(doc_scores, logits)
        self.assertTrue(torch.isfinite(probs).all())
        torch.testing.assert_close(probs, paper_mixture(doc_scores, logits), atol=1e-6, rtol=0)

    def test_single_document(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        expected = torch.softmax(logits[0], dim=-1)
        torch.testing.assert_close(self.mixed(torch.tensor([0.3]), logits), expected, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
