import unittest

from flashrag.dataset import Dataset
from flashrag.pipeline import ConditionalPipeline, SequentialPipeline


class FakeJudger:
    def __init__(self, *results):
        self.results = list(results)

    def judge(self, dataset):
        return self.results.pop(0)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def batch_search(self, queries, return_score=False):
        self.calls.append(list(queries))
        return [[{"contents": f"doc for {query}"}] for query in queries], [[1.0] for _ in queries]


class EchoGenerator:
    """Return the prompts as predictions, so the tests can see which template was used."""

    def __init__(self):
        self.calls = []

    def generate(self, prompts):
        self.calls.append(list(prompts))
        return list(prompts)


class FakePromptTemplate:
    def __init__(self, name):
        self.name = name

    def get_string(self, question, retrieval_result=None):
        docs = "" if retrieval_result is None else f" [{retrieval_result[0]['contents']}]"
        return f"{self.name}: {question}{docs}"


def build_pipeline(*judge_results):
    pipeline = ConditionalPipeline.__new__(ConditionalPipeline)
    pipeline.judger = FakeJudger(*judge_results)
    pipeline.retriever = FakeRetriever()
    pipeline.generator = EchoGenerator()
    pipeline.zero_shot_templete = FakePromptTemplate("zero-shot")
    pipeline.evaluate = lambda dataset, do_eval=True, pred_process_fun=None: dataset

    sequential = SequentialPipeline.__new__(SequentialPipeline)
    sequential.retriever = pipeline.retriever
    sequential.generator = pipeline.generator
    sequential.prompt_template = FakePromptTemplate("rag")
    sequential.refiner = None
    sequential.use_fid = False
    sequential.evaluate = pipeline.evaluate
    pipeline.sequential_pipeline = sequential
    return pipeline


def build_dataset(*questions):
    return Dataset(config={"dataset_name": "test"}, data=[{"id": q, "question": q} for q in questions])


class TestConditionalPipeline(unittest.TestCase):
    def test_run_keeps_question_order_for_mixed_decisions(self):
        pipeline = build_pipeline([False, True, False])

        result = pipeline.run(build_dataset("q1", "q2", "q3"))

        self.assertEqual(result.id, ["q1", "q2", "q3"])
        self.assertEqual(result.pred, ["zero-shot: q1", "rag: q2 [doc for q2]", "zero-shot: q3"])

    def test_run_when_every_question_needs_retrieval(self):
        pipeline = build_pipeline([True, True])

        result = pipeline.run(build_dataset("q1", "q2"))

        self.assertEqual(result.pred, ["rag: q1 [doc for q1]", "rag: q2 [doc for q2]"])
        self.assertEqual(len(pipeline.generator.calls), 1)

    def test_run_when_no_question_needs_retrieval(self):
        pipeline = build_pipeline([False, False])

        result = pipeline.run(build_dataset("q1", "q2"))

        self.assertEqual(result.pred, ["zero-shot: q1", "zero-shot: q2"])
        self.assertEqual(pipeline.retriever.calls, [])

    def test_second_run_still_puts_retrieved_docs_in_the_prompt(self):
        pipeline = build_pipeline([True, False], [True, False])

        for _ in range(2):
            result = pipeline.run(build_dataset("q1", "q2"))
            self.assertEqual(result.pred, ["rag: q1 [doc for q1]", "zero-shot: q2"])

    def test_failed_generation_restores_the_rag_prompt(self):
        pipeline = build_pipeline([False], [True])
        generator = pipeline.sequential_pipeline.generator
        pipeline.sequential_pipeline.generator = None

        with self.assertRaises(AttributeError):
            pipeline.run(build_dataset("q1"))

        pipeline.sequential_pipeline.generator = generator
        self.assertEqual(pipeline.run(build_dataset("q1")).pred, ["rag: q1 [doc for q1]"])


if __name__ == "__main__":
    unittest.main()
