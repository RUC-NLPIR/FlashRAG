import unittest

from flashrag.retriever.utils import parse_query, set_default_instruction

BGE_EN = "Represent this sentence for searching relevant passages: "
BGE_ZH = "为这个句子生成表示以用于检索相关文章："
TASK = "Given a web search query, retrieve relevant passages that answer the query"


def instruction(name, path=None, **kwargs):
    if path is not None:
        kwargs["model_path"] = path
    return set_default_instruction(name, **kwargs)


class TestDefaultInstruction(unittest.TestCase):
    def test_bge_v1_models_keep_their_query_instruction(self):
        self.assertEqual(instruction("bge"), BGE_EN)
        self.assertEqual(instruction("bge", "BAAI/bge-base-en-v1.5"), BGE_EN)
        self.assertEqual(instruction("BAAI/bge-large-zh-v1.5"), BGE_ZH)
        self.assertEqual(instruction("bge", is_query=False), "")

    def test_bge_models_without_the_instruction_get_none(self):
        for name, path in [
            ("bge-m3", None),
            ("bge", "BAAI/bge-m3"),
            ("BAAI/bge-multilingual-gemma2", None),
            ("BAAI/bge-en-icl", None),
        ]:
            with self.subTest(name=name, path=path):
                self.assertEqual(instruction(name, path), "")
                self.assertEqual(instruction(name, path, is_query=False), "")

    def test_instruction_tuned_models_instruct_queries_only(self):
        self.assertEqual(instruction("Qwen/Qwen3-Embedding-0.6B"), f"Instruct: {TASK}\nQuery:")
        self.assertEqual(instruction("qwen3", "Qwen/Qwen3-Embedding-8B"), f"Instruct: {TASK}\nQuery:")
        self.assertEqual(instruction("Alibaba-NLP/gte-Qwen2-7B-instruct"), f"Instruct: {TASK}\nQuery: ")
        for name in ["Qwen/Qwen3-Embedding-0.6B", "Alibaba-NLP/gte-Qwen2-7B-instruct"]:
            with self.subTest(name=name):
                self.assertEqual(instruction(name, is_query=False), "")

    def test_e5_prefixes_are_unchanged(self):
        self.assertEqual(instruction("e5"), "query: ")
        self.assertEqual(instruction("e5", "intfloat/e5-base-v2"), "query: ")
        self.assertEqual(instruction("e5", is_query=False), "passage: ")

    def test_parse_query_uses_the_model_path(self):
        self.assertEqual(parse_query("bge", ["what is rag"], model_path="BAAI/bge-m3"), ["what is rag"])
        self.assertEqual(
            parse_query("bge", ["what is rag"], model_path="BAAI/bge-base-en-v1.5"),
            [BGE_EN + "what is rag"],
        )


if __name__ == "__main__":
    unittest.main()
