import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from flashrag.generator import HFCausalLMGenerator
from flashrag.generator.stop_word_criteria import StopWordCriteria


class CityAnswers:
    """Force deterministic continuations while using Transformers' generation loop."""

    def __init__(self, vocab):
        self.next_id = {
            vocab[current]: vocab[following]
            for current, following in [
                ("now", "Lyon"),
                ("Lyon", "###"),
                ("###", "Paris"),
                ("Paris", "in"),
                ("in", "France"),
                ("France", "###"),
            ]
        }

    def __call__(self, input_ids, scores):
        scores.fill_(-torch.inf)
        for row, token in enumerate(input_ids[:, -1].tolist()):
            scores[row, self.next_id[token]] = 0
        return scores


class TestHFStopWords(unittest.TestCase):
    def setUp(self):
        vocab = {word: i for i, word in enumerate("<eos> Name a city now ### Paris in France Lyon".split())}
        backend = Tokenizer(models.WordLevel(vocab=vocab))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        generator = HFCausalLMGenerator.__new__(HFCausalLMGenerator)
        generator.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="<eos>", eos_token="<eos>", padding_side="left"
        )
        config = GPT2Config(
            vocab_size=len(vocab),
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=32,
            pad_token_id=0,
            bos_token_id=0,
            eos_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            generator.model = GPT2LMHeadModel(config).eval()
        generator.model_name = "gpt2"
        generator.max_input_len = 16
        generator.generation_params = {
            "max_new_tokens": 6,
            "do_sample": False,
            "stop": ["###"],
            "logits_processor": [CityAnswers(vocab)],
        }
        self.generator = generator

    def test_shorter_prompt_cannot_stop_a_left_padded_batch(self):
        answers = self.generator.generate(["Name a city in France now", "Name ###"], batch_size=2)
        self.assertEqual(answers, ["Lyon", "Paris in France"])

    def test_later_batch_uses_its_own_prompt_width(self):
        answers = self.generator.generate(["now", "Name a city ###"], batch_size=1)
        self.assertEqual(answers, ["Lyon", "Paris in France"])

    def test_truncation_does_not_hide_a_generated_stop_word(self):
        self.generator.max_input_len = 2
        answers, scores = self.generator.generate(["Name now in France"], batch_size=1, return_scores=True)
        self.assertEqual(answers, ["Lyon"])
        self.assertEqual(len(scores[0]), 2)

    def test_extraction_uses_the_input_width_for_each_beam(self):
        tokenizer = self.generator.tokenizer
        prompts = tokenizer(["Name a city now", "Name ###"], padding=True, return_tensors="pt").input_ids
        criteria = StopWordCriteria(tokenizer, prompts, ["###"])
        suffixes = tokenizer(["Paris ###", "Lyon ###"] * 2, return_tensors="pt").input_ids
        outputs = torch.cat([prompts.repeat_interleave(2, dim=0), suffixes], dim=1)
        self.assertEqual(criteria.extract_answers(outputs, strip_stopword=False), ["Paris ###", "Lyon ###"] * 2)
