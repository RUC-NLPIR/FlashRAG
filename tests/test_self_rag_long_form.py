import math
import unittest
from types import SimpleNamespace

from flashrag.dataset import Dataset
from flashrag.pipeline import SelfRAGPipeline

TOKENS = [
    *SelfRAGPipeline.rel_tokens_names,
    *SelfRAGPipeline.retrieval_tokens_names,
    *SelfRAGPipeline.ground_tokens_names,
    *SelfRAGPipeline.utility_tokens_names,
]
TOKEN_IDS = {token: idx for idx, token in enumerate(TOKENS)}


def token_ids(names):
    return {name: TOKEN_IDS[name] for name in names}


def make_output(text, relevance, retrieval=None):
    """Build a vLLM-like output that starts with a relevance token.

    `retrieval` is the probability of [Retrieval] where the model wrote [No Retrieval].
    """
    steps = [("[Relevant]", {"[Relevant]": relevance, "[Irrelevant]": 1 - relevance})]
    if retrieval is not None:
        steps.append(("[No Retrieval]", {"[Retrieval]": retrieval, "[No Retrieval]": 1 - retrieval}))
    output = SimpleNamespace(
        text=text,
        token_ids=[TOKEN_IDS[token] for token, _ in steps],
        logprobs=[
            {TOKEN_IDS[name]: SimpleNamespace(logprob=math.log(prob)) for name, prob in probs.items()}
            for _, probs in steps
        ],
        cumulative_logprob=0.0,
    )
    return SimpleNamespace(outputs=[output])


class FakeRetriever:
    def __init__(self, doc_num):
        self.docs = [{"id": str(idx), "contents": f"title {idx}\ntext {idx}"} for idx in range(doc_num)]

    def batch_search(self, queries):
        return [self.docs for _ in queries]


class FakePromptTemplate:
    def get_string(self, question):
        return question


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = outputs

    def generate(self, prompts, **kwargs):
        assert len(prompts) == len(self.outputs)
        return self.outputs


def build_pipeline(outputs):
    pipeline = SelfRAGPipeline.__new__(SelfRAGPipeline)
    pipeline.task = "asqa"
    pipeline.mode = "always_retrieve"
    pipeline.threshold = 0.2
    pipeline.max_depth = 2
    pipeline.beam_width = 2
    pipeline.w_rel = pipeline.w_sup = pipeline.w_use = 1.0
    pipeline.use_seqscore = True
    pipeline.ignore_cont = True
    pipeline.rel_tokens = token_ids(SelfRAGPipeline.rel_tokens_names)
    pipeline.ret_tokens = token_ids(SelfRAGPipeline.retrieval_tokens_names)
    pipeline.grd_tokens = token_ids(SelfRAGPipeline.ground_tokens_names)
    pipeline.ut_tokens = token_ids(SelfRAGPipeline.utility_tokens_names)
    pipeline.retriever = FakeRetriever(len(outputs))
    pipeline.prompt_template = FakePromptTemplate()
    pipeline.generator = FakeGenerator(outputs)
    return pipeline


def run_long_form(outputs):
    dataset = Dataset(config={"dataset_name": "asqa"}, data=[{"id": "1", "question": "q"}])
    return build_pipeline(outputs).run_batch_pred_long_form(dataset)[0]


class TestSelfRAGLongForm(unittest.TestCase):
    def test_answer_comes_from_the_best_scored_document(self):
        for best_idx in range(3):
            with self.subTest(best_idx=best_idx):
                outputs = [
                    make_output(f"[Relevant]Answer {idx}.", 0.9 if idx == best_idx else 0.1)
                    for idx in range(3)
                ]

                item = run_long_form(outputs)

                self.assertEqual(item.pred, f"Answer {best_idx} [1].")
                best_ctx = item.intermediate_result["ctxs"][0][-1]
                self.assertEqual(best_ctx["id"], str(best_idx))

    def test_each_document_keeps_its_own_prediction_and_score(self):
        outputs = [make_output(f"[Relevant]Answer {idx}.", rel) for idx, rel in enumerate([0.3, 0.8, 0.5])]

        _, preds, scores, _ = build_pipeline(outputs).critic_preds(outputs)

        self.assertEqual(preds, [f"[Relevant]Answer {idx}." for idx in range(3)])
        for score, relevance in zip(scores, [0.3, 0.8, 0.5]):
            self.assertAlmostEqual(score, 1.0 + relevance)

    def test_retrieval_token_is_updated_for_each_document(self):
        outputs = [
            make_output("[Relevant]A.[No Retrieval]", 0.9, retrieval=0.6),
            make_output("[Relevant]B.[No Retrieval]", 0.9, retrieval=0.01),
            make_output("[Relevant]C.", 0.9),
        ]

        results, preds, _, _ = build_pipeline(outputs).critic_preds(outputs)

        self.assertIn("[Retrieval]", preds[0])
        self.assertNotIn("[Retrieval]", preds[1])
        self.assertEqual(preds[2], "[Relevant]C.")
        # The short-form results keep the text of the model.
        self.assertEqual(results["retrieval_0"]["pred"], "[Relevant]A.[No Retrieval]")

    def test_second_best_path_is_used_when_the_best_has_no_text(self):
        outputs = [make_output("[Relevant]Answer 0.", 0.5), make_output("[Relevant]", 0.9)]

        self.assertEqual(run_long_form(outputs).pred, "Answer 0 [1].")

    def test_single_document(self):
        self.assertEqual(run_long_form([make_output("[Relevant]Answer 0.", 0.9)]).pred, "Answer 0 [1].")


if __name__ == "__main__":
    unittest.main()
