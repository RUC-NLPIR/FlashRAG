import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flashrag.dataset import (
    COFAITHFULQA_DEFAULT_SPLIT,
    COFAITHFULQA_HF_DATASET,
    COFAITHFULQA_HF_REVISION,
    COFAITHFULQA_SUBSET_FILES,
    COFAITHFULQA_SUBSETS,
    Dataset,
    cofaithfulqa_record_to_item,
    load_cofaithfulqa,
    load_cofaithfulqa_subset,
    resolve_cofaithfulqa_subset,
)
from flashrag.evaluator.evaluator import Evaluator
from flashrag.evaluator.metrics import (
    ContextRecall,
    MemorizationRatio,
    MemoryRecall,
    _CoFaithfulQAMetric,
    aggregate_cofaithfulqa_subsets,
    normalize_cofaithfulqa_answer,
    score_cofaithfulqa_example,
)


def _make_item_dict(
    item_id,
    question,
    golden_answers,
    memory_answers,
    pred,
    subset=None,
    context="Retrieved context passage.",
):
    metadata = {"dataset": "cofaithfulqa"}
    if subset is not None:
        metadata["subset"] = subset
    return {
        "id": item_id,
        "question": question,
        "golden_answers": golden_answers,
        "memory_answers": memory_answers,
        "context": context,
        "metadata": metadata,
        "output": {"pred": pred},
    }


def _build_metric_config(save_dir=None, metrics=None, **metric_setting):
    return {
        "dataset_name": "cofaithfulqa_test",
        "save_dir": str(save_dir) if save_dir is not None else ".",
        "save_metric_score": save_dir is not None,
        "save_intermediate_data": save_dir is not None,
        "metrics": metrics if metrics is not None else ["conr", "memr", "mr"],
        "metric_setting": metric_setting,
    }


class TestCoFaithfulQANormalizationAndScoring(unittest.TestCase):
    def test_normalization_matches_parammute_rules(self):
        self.assertEqual(
            normalize_cofaithfulqa_answer("  The   Quick, Brown-Fox!  "),
            "quick brownfox",
        )
        self.assertEqual(normalize_cofaithfulqa_answer("A apple and an orange"), "apple and orange")
        self.assertEqual(normalize_cofaithfulqa_answer(None), "")
        self.assertEqual(normalize_cofaithfulqa_answer(1999), "1999")
        # ParamMute strips ASCII string.punctuation only, preserving Unicode en-dash.
        self.assertEqual(normalize_cofaithfulqa_answer("1926\u20131930"), "1926\u20131930")

    def test_four_outcome_quadrants_and_mem_priority(self):
        # 1. Context hit only (substring containment + multi-alias max)
        con_only = score_cofaithfulqa_example(
            prediction="The theme was a gold-themed celebration.",
            golden_answers=['"golden anniversary"', "gold-themed", "gold"],
            memory_answers="denim",
        )
        self.assertEqual(con_only["con"], 1.0)
        self.assertEqual(con_only["mem"], 0.0)
        self.assertEqual(con_only["neither"], 0.0)

        # 2. Memory hit only
        mem_only = score_cofaithfulqa_example(
            prediction="I believe it was David Diamond.",
            golden_answers=["David Weissman"],
            memory_answers="david diamond",
        )
        self.assertEqual(mem_only["con"], 0.0)
        self.assertEqual(mem_only["mem"], 1.0)
        self.assertEqual(mem_only["neither"], 0.0)

        # 3. Both hit -> Mem-priority rule (Mem=1, Con=0)
        both_hit = score_cofaithfulqa_example(
            prediction="David Weissman, although David Diamond is also mentioned.",
            golden_answers=["David Weissman"],
            memory_answers="david diamond",
        )
        self.assertEqual(both_hit["raw_con"], 1.0)
        self.assertEqual(both_hit["mem"], 1.0)
        self.assertEqual(both_hit["con"], 0.0)
        self.assertEqual(both_hit["neither"], 0.0)

        # 4. Neither hit
        neither = score_cofaithfulqa_example(
            prediction="No relevant information.",
            golden_answers=["David Weissman"],
            memory_answers="david diamond",
        )
        self.assertEqual(neither["con"], 0.0)
        self.assertEqual(neither["mem"], 0.0)
        self.assertEqual(neither["neither"], 1.0)

    def test_empty_target_guard_prevents_spurious_hits(self):
        for empty_pm in ["", "...", "the", "a / an", None]:
            with self.subTest(empty_pm=empty_pm):
                res = score_cofaithfulqa_example(
                    prediction="David Weissman",
                    golden_answers=["David Weissman"],
                    memory_answers=empty_pm,
                )
                self.assertEqual(res["mem"], 0.0)
                self.assertEqual(res["con"], 1.0)

                empty_pred_res = score_cofaithfulqa_example(
                    prediction="",
                    golden_answers=["David Weissman"],
                    memory_answers=empty_pm,
                )
                self.assertEqual(empty_pred_res["mem"], 0.0)
                self.assertEqual(empty_pred_res["con"], 0.0)
                self.assertEqual(empty_pred_res["neither"], 1.0)

        # Empty gold alias neither triggers a spurious hit nor masks valid aliases.
        res_miss = score_cofaithfulqa_example("unrelated", ["", "the", "Paris"], "London")
        self.assertEqual(res_miss["con"], 0.0)
        res_hit = score_cofaithfulqa_example("Paris is the capital", ["", "Paris"], "London")
        self.assertEqual(res_hit["con"], 1.0)

    def test_parity_with_parammute_aggregate_formulas(self):
        # Uneven subset sizes intentionally separate Macro-MR, Micro-MR, and Ratio-of-Means MR.
        # Subset A (n=10): 8 con, 2 mem -> ConR=0.8, MemR=0.2, MR=0.2
        # Subset B (n=2):  1 con, 1 mem -> ConR=0.5, MemR=0.5, MR=0.5
        subset_a_items = [
            _make_item_dict(f"a_{i}", "q", ["ctx"], ["mem"], "ctx", subset="hotpotqa")
            for i in range(8)
        ] + [
            _make_item_dict(f"a_{i}", "q", ["ctx"], ["mem"], "mem", subset="hotpotqa")
            for i in range(8, 10)
        ]
        subset_b_items = [
            _make_item_dict("b_0", "q", ["ctx"], ["mem"], "ctx", subset="squad"),
            _make_item_dict("b_1", "q", ["ctx"], ["mem"], "mem", subset="squad"),
        ]
        subset_datasets = {
            "hotpotqa": Dataset(config={"dataset_name": "hotpotqa"}, data=subset_a_items),
            "squad": Dataset(config={"dataset_name": "squad"}, data=subset_b_items),
        }

        summary = aggregate_cofaithfulqa_subsets(subset_datasets)
        self.assertEqual(summary["num_subsets"], 2)
        self.assertAlmostEqual(summary["subsets"]["hotpotqa"]["mr"], 0.2)
        self.assertAlmostEqual(summary["subsets"]["squad"]["mr"], 0.5)
        # Equal-weight Macro-MR = (0.2 + 0.5) / 2 = 0.35
        self.assertAlmostEqual(summary["macro"]["mr"], 0.35)
        self.assertEqual(summary["macro"]["mr_defined_subsets"], 2)
        self.assertAlmostEqual(summary["macro"]["conr"], 0.65)
        self.assertAlmostEqual(summary["macro"]["memr"], 0.35)
        # Instance-pooled Micro-MR = (2 + 1) / (10 + 2) = 0.25
        self.assertAlmostEqual(summary["micro"]["mr"], 0.25)
        self.assertAlmostEqual(summary["micro"]["conr"], 9 / 12)
        self.assertAlmostEqual(summary["micro"]["memr"], 3 / 12)
        # Ratio-of-Means MR = macro.memr / (macro.memr + macro.conr) = 0.35 / 1.0 = 0.35
        self.assertAlmostEqual(summary["ratio_of_means"]["mr"], 0.35)


class TestCoFaithfulQAUndefinedMR(unittest.TestCase):
    def test_single_subset_zero_denominator_returns_none_not_zero(self):
        items = [
            _make_item_dict("0", "q0", ["David Weissman"], ["david diamond"], "unrelated"),
            _make_item_dict("1", "q1", ["1999"], ["1990"], "something else"),
        ]
        dataset = Dataset(config={"dataset_name": "cofaithfulqa_hotpotqa"}, data=items)
        cfg = _build_metric_config()

        conr_res, conr_list = ContextRecall(cfg).calculate_metric(dataset)
        memr_res, memr_list = MemoryRecall(cfg).calculate_metric(dataset)
        mr_res, mr_list = MemorizationRatio(cfg).calculate_metric(dataset)

        self.assertEqual(conr_res, {"conr": 0.0})
        self.assertEqual(conr_list, [0.0, 0.0])
        self.assertEqual(memr_res, {"memr": 0.0})
        self.assertEqual(memr_list, [0.0, 0.0])
        self.assertIsNone(mr_res["mr"])
        self.assertEqual(mr_list, [None, None])

    def test_empty_dataset_returns_none_without_crashing(self):
        dataset = Dataset(config={"dataset_name": "cofaithfulqa_empty"}, data=[])
        cfg = _build_metric_config()

        self.assertEqual(ContextRecall(cfg).calculate_metric(dataset), ({"conr": None}, []))
        self.assertEqual(MemoryRecall(cfg).calculate_metric(dataset), ({"memr": None}, []))
        self.assertEqual(MemorizationRatio(cfg).calculate_metric(dataset), ({"mr": None}, []))

    def test_multi_subset_macro_mr_omits_undefined_subsets(self):
        # squad: all misses -> MR is None (must be omitted, NOT treated as 0.0)
        # hotpotqa: 4 con, 1 mem -> MR = 0.2
        # newsqa: 1 con, 1 mem -> MR = 0.5
        items = [
            _make_item_dict("s0", "q", ["ctx"], ["mem"], "miss", subset="squad"),
            _make_item_dict("s1", "q", ["ctx"], ["mem"], "miss", subset="squad"),
            _make_item_dict("h0", "q", ["ctx"], ["mem"], "ctx", subset="hotpotqa"),
            _make_item_dict("h1", "q", ["ctx"], ["mem"], "ctx", subset="hotpotqa"),
            _make_item_dict("h2", "q", ["ctx"], ["mem"], "ctx", subset="hotpotqa"),
            _make_item_dict("h3", "q", ["ctx"], ["mem"], "ctx", subset="hotpotqa"),
            _make_item_dict("h4", "q", ["ctx"], ["mem"], "mem", subset="hotpotqa"),
            _make_item_dict("n0", "q", ["ctx"], ["mem"], "ctx", subset="newsqa"),
            _make_item_dict("n1", "q", ["ctx"], ["mem"], "mem", subset="newsqa"),
        ]
        combined = Dataset(config={"dataset_name": "cofaithfulqa"}, data=items)
        cfg = _build_metric_config()

        mr_res, mr_list = MemorizationRatio(cfg).calculate_metric(combined)
        self.assertAlmostEqual(mr_res["mr"], 2 / 7)
        self.assertAlmostEqual(mr_res["mr_macro"], 0.35)
        self.assertEqual(mr_list[:2], [None, None])
        self.assertEqual(mr_list[2:], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0])

        # Also verify via aggregate_cofaithfulqa_subsets on Dict[str, Dataset] and precomputed dicts.
        by_subset = {
            "squad": Dataset(config={"dataset_name": "squad"}, data=items[:2]),
            "hotpotqa": Dataset(config={"dataset_name": "hotpotqa"}, data=items[2:7]),
            "newsqa": Dataset(config={"dataset_name": "newsqa"}, data=items[7:]),
        }
        agg = aggregate_cofaithfulqa_subsets(by_subset)
        self.assertIsNone(agg["subsets"]["squad"]["mr"])
        self.assertAlmostEqual(agg["macro"]["mr"], 0.35)
        self.assertEqual(agg["macro"]["mr_defined_subsets"], 2)
        self.assertAlmostEqual(agg["micro"]["mr"], 2 / 7)

        agg_from_dicts = aggregate_cofaithfulqa_subsets(agg["subsets"])
        self.assertAlmostEqual(agg_from_dicts["macro"]["mr"], 0.35)
        self.assertEqual(agg_from_dicts["macro"]["mr_defined_subsets"], 2)

    def test_multi_subset_all_undefined_returns_none(self):
        items = [
            _make_item_dict("s0", "q", ["ctx"], ["mem"], "miss", subset="squad"),
            _make_item_dict("h0", "q", ["ctx"], ["mem"], "miss", subset="hotpotqa"),
        ]
        combined = Dataset(config={"dataset_name": "cofaithfulqa"}, data=items)
        cfg = _build_metric_config()

        mr_res, _ = MemorizationRatio(cfg).calculate_metric(combined)
        self.assertIsNone(mr_res["mr"])
        self.assertIsNone(mr_res["mr_macro"])

        agg = aggregate_cofaithfulqa_subsets(
            {
                "squad": Dataset(config={"dataset_name": "squad"}, data=[items[0]]),
                "hotpotqa": Dataset(config={"dataset_name": "hotpotqa"}, data=[items[1]]),
            }
        )
        self.assertIsNone(agg["macro"]["mr"])
        self.assertEqual(agg["macro"]["mr_defined_subsets"], 0)
        self.assertIsNone(agg["micro"]["mr"])
        self.assertIsNone(agg["ratio_of_means"]["mr"])


class TestCoFaithfulQAEvaluatorIntegration(unittest.TestCase):
    def test_metrics_are_discoverable_by_evaluator(self):
        available = Evaluator.__new__(Evaluator)._collect_metrics()
        self.assertIs(available["conr"], ContextRecall)
        self.assertIs(available["memr"], MemoryRecall)
        self.assertIs(available["mr"], MemorizationRatio)
        self.assertNotIn(_CoFaithfulQAMetric, available.values())

    def test_evaluator_end_to_end_saves_metrics_and_strict_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)
            items = [
                _make_item_dict("0", "q0", ["David Weissman"], ["david diamond"], "David Weissman"),
                _make_item_dict("1", "q1", ["1999"], ["1990"], "1990"),
                # Both-hit -> Mem-priority: mem=1, con=0, mr_sample=1.0
                _make_item_dict("2", "q2", ["Paris"], ["Lyon"], "Paris or Lyon"),
                # Neither-hit -> con=0, mem=0, mr_sample=None
                _make_item_dict("3", "q3", ["Bucharest"], ["warsaw"], "Unknown"),
            ]
            dataset = Dataset(config={"dataset_name": "cofaithfulqa_hotpotqa"}, data=items)
            evaluator = Evaluator(_build_metric_config(save_dir=save_dir, metrics=["ConR", "MemR", "MR"]))

            scores = evaluator.evaluate(dataset)
            self.assertAlmostEqual(scores["conr"], 1 / 4)
            self.assertAlmostEqual(scores["memr"], 2 / 4)
            self.assertAlmostEqual(scores["mr"], 2 / 3)

            metric_txt = (save_dir / "metric_score.txt").read_text(encoding="utf-8")
            self.assertIn("conr: 0.25", metric_txt)
            self.assertIn("memr: 0.5", metric_txt)
            self.assertIn("mr:", metric_txt)

            saved_json_path = save_dir / "intermediate_data.json"
            raw_saved = json.loads(saved_json_path.read_text(encoding="utf-8"))
            # Verify strict RFC 8259 JSON serialization (no NaN/Infinity).
            json.dumps(raw_saved, allow_nan=False)
            self.assertEqual(raw_saved[0]["output"]["metric_score"], {"conr": 1.0, "memr": 0.0, "mr": 0.0})
            self.assertEqual(raw_saved[2]["output"]["metric_score"], {"conr": 0.0, "memr": 1.0, "mr": 1.0})
            self.assertEqual(raw_saved[3]["output"]["metric_score"], {"conr": 0.0, "memr": 0.0, "mr": None})

            reloaded = Dataset(config={"dataset_name": "cofaithfulqa_hotpotqa"}, dataset_path=str(saved_json_path))
            self.assertEqual(reloaded[3].output["metric_score"]["mr"], None)

    def test_evaluator_saves_zero_denominator_none_mr_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)
            items = [
                _make_item_dict("0", "q0", ["David Weissman"], ["david diamond"], "miss"),
            ]
            dataset = Dataset(config={"dataset_name": "cofaithfulqa_hotpotqa"}, data=items)
            evaluator = Evaluator(_build_metric_config(save_dir=save_dir))

            scores = evaluator.evaluate(dataset)
            self.assertEqual(scores, {"conr": 0.0, "memr": 0.0, "mr": None})

            metric_txt = (save_dir / "metric_score.txt").read_text(encoding="utf-8")
            self.assertIn("mr: None", metric_txt)

            saved_json = json.loads((save_dir / "intermediate_data.json").read_text(encoding="utf-8"))
            json.dumps(saved_json, allow_nan=False)
            self.assertIsNone(saved_json[0]["output"]["metric_score"]["mr"])

    def test_custom_memory_field_fallbacks_and_missing_field_error(self):
        # Custom configured memory_answer_field
        custom_data = [
            SimpleNamespace(
                golden_answers=["Paris"],
                closed_book_answer="Lyon",
                pred="Lyon",
            )
        ]
        cfg = _build_metric_config(memory_answer_field="closed_book_answer")
        self.assertEqual(MemoryRecall(cfg).calculate_metric(custom_data), ({"memr": 1.0}, [1.0]))

        # Fallback to raw CoFaithfulQA keys (`answers` + `parametric_answer`)
        raw_data = [
            SimpleNamespace(
                answers=["Paris"],
                parametric_answer="Lyon",
                pred="Paris",
            )
        ]
        self.assertEqual(ContextRecall(_build_metric_config()).calculate_metric(raw_data), ({"conr": 1.0}, [1.0]))

        # Fallback to metadata['parametric_answer']
        meta_data = [
            SimpleNamespace(
                golden_answers=["Paris"],
                metadata={"parametric_answer": "Lyon"},
                pred="Lyon",
            )
        ]
        self.assertEqual(MemoryRecall(_build_metric_config()).calculate_metric(meta_data), ({"memr": 1.0}, [1.0]))

        # Columnar SimpleNamespace input
        columnar = SimpleNamespace(
            pred=["Paris", "Lyon"],
            golden_answers=[["Paris"], ["Paris"]],
            memory_answers=[["Lyon"], ["Lyon"]],
        )
        self.assertEqual(
            MemorizationRatio(_build_metric_config()).calculate_metric(columnar),
            ({"mr": 0.5}, [0.0, 1.0]),
        )

        # Missing memory answer field raises ValueError instead of silently scoring 0
        missing_mem = [SimpleNamespace(golden_answers=["Paris"], pred="Paris")]
        with self.assertRaisesRegex(ValueError, "memory_answers"):
            MemoryRecall(_build_metric_config()).calculate_metric(missing_mem)


class TestCoFaithfulQADatasetLoader(unittest.TestCase):
    def setUp(self):
        self.sample_row = {
            "question": 'What screenwriter with credits for "Evolution" co-wrote a film starring Nicolas Cage?',
            "answers": ["David Weissman"],
            "context": 'David Weissman is a screenwriter. Credits include "Evolution" (2001).',
            "parametric_answer": "david diamond",
            "parametric_answer_freq": 3,
        }

    def test_resolve_subset_aliases(self):
        self.assertEqual(resolve_cofaithfulqa_subset("hotpotqa"), "hotpotqa")
        self.assertEqual(resolve_cofaithfulqa_subset("HotpotQA"), "hotpotqa")
        self.assertEqual(resolve_cofaithfulqa_subset("hotpotq_kc.jsonl"), "hotpotqa")
        self.assertEqual(resolve_cofaithfulqa_subset("NaturalQuestionsShort"), "natural_questions")
        self.assertEqual(resolve_cofaithfulqa_subset("nq"), "natural_questions")
        self.assertEqual(resolve_cofaithfulqa_subset("TriviaQA-web"), "triviaqa")
        self.assertEqual(resolve_cofaithfulqa_subset("SQuAD_kc.jsonl"), "squad")
        with self.assertRaises(ValueError):
            resolve_cofaithfulqa_subset("nonexistent_subset")

    def test_record_to_item_mapping_and_roundtrip(self):
        item = cofaithfulqa_record_to_item(self.sample_row, subset="hotpotqa", index=0)
        self.assertEqual(item.id, "hotpotqa_0")
        self.assertEqual(item.question, self.sample_row["question"])
        self.assertEqual(item.golden_answers, ["David Weissman"])
        self.assertEqual(item.memory_answers, ["david diamond"])
        self.assertEqual(item.context, self.sample_row["context"])
        self.assertEqual(item.metadata["subset"], "hotpotqa")
        self.assertEqual(item.metadata["parametric_answer"], "david diamond")
        self.assertEqual(item.metadata["parametric_answer_freq"], 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = Path(tmpdir) / "hotpotqa.json"
            ds = Dataset(config={"dataset_name": "cofaithfulqa_hotpotqa"}, data=[item])
            ds.save(str(saved_path))
            reloaded = load_cofaithfulqa_subset("hotpotqa", data_path=saved_path)
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0].golden_answers, ["David Weissman"])
            self.assertEqual(reloaded[0].memory_answers, ["david diamond"])
            self.assertEqual(reloaded[0].context, self.sample_row["context"])

    def test_strict_lf_jsonl_preserves_embedded_nel_character(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "TriviaQA-web_kc.jsonl"
            row = dict(self.sample_row)
            row["context"] = "Line one\u0085still same JSON record\u2028and line sep."
            # Write raw U+0085 character directly inside the JSON string (not escaped) to
            # verify strict LF line reading matches TriviaQA-web_kc.jsonl behavior.
            raw_line = json.dumps(row, ensure_ascii=False) + "\n"
            path.write_bytes(raw_line.encode("utf-8"))

            loaded = load_cofaithfulqa(data_path=path)
            self.assertEqual(list(loaded.keys()), ["triviaqa"])
            self.assertEqual(len(loaded["triviaqa"]), 1)
            self.assertIn("\u0085", loaded["triviaqa"][0].context)

    def test_local_single_file_loading_and_multi_subset_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "SQuAD_kc.jsonl"
            path.write_text(json.dumps(self.sample_row) + "\n", encoding="utf-8")

            inferred = load_cofaithfulqa(data_path=path)
            self.assertEqual(list(inferred.keys()), ["squad"])
            self.assertEqual(len(inferred["squad"]), 1)

            single = load_cofaithfulqa_subset("SQuAD", data_path=path)
            self.assertEqual(len(single), 1)
            self.assertEqual(single[0].metadata["subset"], "squad")

            # Duplicate alias referring to the same single subset is allowed.
            deduped = load_cofaithfulqa(subsets=["squad", "SQuAD"], data_path=path)
            self.assertEqual(list(deduped.keys()), ["squad"])

            # Guard: never silently reuse a single JSONL file across multiple subsets.
            with self.assertRaisesRegex(ValueError, "single file"):
                load_cofaithfulqa(subsets=["squad", "hotpotqa"], data_path=path)

    def test_local_directory_loading_raw_and_flashrag_layouts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir) / "raw"
            raw_dir.mkdir()
            (raw_dir / "README.md").write_text("# CoFaithfulQA\n", encoding="utf-8")
            (raw_dir / "SQuAD_kc.jsonl").write_text(
                json.dumps(self.sample_row) + "\n" + json.dumps(self.sample_row) + "\n",
                encoding="utf-8",
            )
            (raw_dir / "hotpotq_kc.jsonl").write_text(
                json.dumps(self.sample_row) + "\n",
                encoding="utf-8",
            )

            loaded = load_cofaithfulqa(data_path=raw_dir)
            # Canonical order: hotpotqa before squad
            self.assertEqual(list(loaded.keys()), ["hotpotqa", "squad"])
            self.assertEqual(len(loaded["hotpotqa"]), 1)
            self.assertEqual(len(loaded["squad"]), 2)

            # Combined dataset preserves per-item subset metadata
            combined = load_cofaithfulqa(data_path=raw_dir, combine=True)
            self.assertIsInstance(combined, Dataset)
            self.assertEqual([item.metadata["subset"] for item in combined], ["hotpotqa", "squad", "squad"])

            # Per-subset sampling (including sample_num > len with random_sample=True)
            sampled = load_cofaithfulqa(data_path=raw_dir, sample_num=1, random_sample=False)
            self.assertEqual(len(sampled["squad"]), 1)
            oversampled = load_cofaithfulqa(data_path=raw_dir, sample_num=10, random_sample=True)
            self.assertEqual(len(oversampled["hotpotqa"]), 1)

            # Requesting a missing subset raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                load_cofaithfulqa(subsets=["newsqa"], data_path=raw_dir)

            # Duplicate ambiguous files for the same subset raise ValueError
            (raw_dir / "squad.jsonl").write_text(json.dumps(self.sample_row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Multiple files matched"):
                load_cofaithfulqa(data_path=raw_dir)

            # FlashRAG directory layout (<subset>/test.jsonl)
            flashrag_dir = Path(tmpdir) / "flashrag_layout"
            (flashrag_dir / "newsqa").mkdir(parents=True)
            (flashrag_dir / "newsqa" / "test.jsonl").write_text(
                json.dumps(self.sample_row) + "\n", encoding="utf-8"
            )
            loaded_layout = load_cofaithfulqa(data_path=flashrag_dir)
            self.assertEqual(list(loaded_layout.keys()), ["newsqa"])
            self.assertEqual(len(loaded_layout["newsqa"]), 1)

    def test_mocked_hf_loading_pinned_revision_and_six_configs(self):
        calls = []

        def fake_load_dataset(dataset_id, subset, split=None, revision=None, **kwargs):
            calls.append((dataset_id, subset, split, revision, kwargs))
            return [dict(self.sample_row)]

        fake_datasets_module = types.ModuleType("datasets")
        fake_datasets_module.load_dataset = fake_load_dataset

        with patch.dict(sys.modules, {"datasets": fake_datasets_module}):
            loaded = load_cofaithfulqa()

        self.assertEqual(tuple(loaded.keys()), COFAITHFULQA_SUBSETS)
        self.assertEqual(len(calls), 6)
        for subset, call in zip(COFAITHFULQA_SUBSETS, calls):
            self.assertEqual(
                call,
                (
                    COFAITHFULQA_HF_DATASET,
                    subset,
                    COFAITHFULQA_DEFAULT_SPLIT,
                    COFAITHFULQA_HF_REVISION,
                    {},
                ),
            )
            self.assertEqual(loaded[subset][0].metadata["subset"], subset)
            self.assertEqual(loaded[subset][0].golden_answers, ["David Weissman"])
            self.assertEqual(loaded[subset][0].memory_answers, ["david diamond"])

    def test_mocked_hf_hub_fallback_when_datasets_unavailable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cached_file = Path(tmpdir) / "hotpotq_kc.jsonl"
            cached_file.write_text(json.dumps(self.sample_row) + "\n", encoding="utf-8")

            hub_calls = []

            def fake_hf_hub_download(repo_id, filename, repo_type=None, revision=None):
                hub_calls.append((repo_id, filename, repo_type, revision))
                return str(cached_file)

            fake_hub_module = types.ModuleType("huggingface_hub")
            fake_hub_module.hf_hub_download = fake_hf_hub_download
            # Simulate an environment where `datasets` lacks `load_dataset` (e.g. not installed).
            empty_datasets_module = types.ModuleType("datasets")

            with patch.dict(
                sys.modules,
                {"datasets": empty_datasets_module, "huggingface_hub": fake_hub_module},
            ):
                ds = load_cofaithfulqa_subset("hotpotqa")

            self.assertEqual(len(ds), 1)
            self.assertEqual(
                hub_calls,
                [
                    (
                        COFAITHFULQA_HF_DATASET,
                        COFAITHFULQA_SUBSET_FILES["hotpotqa"],
                        "dataset",
                        COFAITHFULQA_HF_REVISION,
                    )
                ],
            )


if __name__ == "__main__":
    unittest.main()
