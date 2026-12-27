from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from flashrag.dataset.dataset import Dataset, Item

COFAITHFULQA_HF_DATASET = "chengpingan/CoFaithfulQA"
COFAITHFULQA_HF_REVISION = "0eb28630fe6187a54b1394227457685acead4181"
COFAITHFULQA_DEFAULT_SPLIT = "test"

COFAITHFULQA_SUBSET_FILES: Dict[str, str] = {
    "hotpotqa": "hotpotq_kc.jsonl",
    "natural_questions": "NaturalQuestionsShort_kc.jsonl",
    "newsqa": "NewsQA_kc.jsonl",
    "searchqa": "SearchQA_kc.jsonl",
    "squad": "SQuAD_kc.jsonl",
    "triviaqa": "TriviaQA-web_kc.jsonl",
}

COFAITHFULQA_SUBSETS: Tuple[str, ...] = tuple(COFAITHFULQA_SUBSET_FILES.keys())

_SUBSET_ALIASES: Dict[str, str] = {
    "hotpotq": "hotpotqa",
    "hotpotqa": "hotpotqa",
    "natural_questions": "natural_questions",
    "naturalquestions": "natural_questions",
    "naturalquestionsshort": "natural_questions",
    "nq": "natural_questions",
    "newsqa": "newsqa",
    "searchqa": "searchqa",
    "squad": "squad",
    "triviaqa": "triviaqa",
    "triviaqa-web": "triviaqa",
    "triviaqa_web": "triviaqa",
}


def _strip_subset_suffixes(name: str) -> str:
    stem = Path(name).name.strip()
    for suffix in (".jsonl", ".json"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if stem.lower().endswith("_kc"):
        stem = stem[:-3]
    return stem.lower()


def resolve_cofaithfulqa_subset(subset: str) -> str:
    """Resolve a CoFaithfulQA subset name or filename alias to its canonical HF config name."""
    if not isinstance(subset, str) or not subset.strip():
        raise ValueError(
            f"CoFaithfulQA subset must be a non-empty string; valid subsets: {list(COFAITHFULQA_SUBSETS)}"
        )
    key = _strip_subset_suffixes(subset)
    if key in _SUBSET_ALIASES:
        return _SUBSET_ALIASES[key]
    raise ValueError(
        f"Unknown CoFaithfulQA subset {subset!r}. Valid subsets: {list(COFAITHFULQA_SUBSETS)}"
    )


def _normalize_subsets(subsets: Optional[Union[str, Sequence[str]]]) -> Optional[List[str]]:
    if subsets is None:
        return None
    if isinstance(subsets, str):
        raw_subsets = [subsets]
    else:
        raw_subsets = list(subsets)
    if not raw_subsets:
        raise ValueError("`subsets` must not be empty when specified.")

    resolved: List[str] = []
    seen = set()
    for subset in raw_subsets:
        canonical = resolve_cofaithfulqa_subset(subset)
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def _infer_subset_from_path(path: Path) -> str:
    key = _strip_subset_suffixes(path.name)
    if key in _SUBSET_ALIASES:
        return _SUBSET_ALIASES[key]
    return path.stem


def _normalize_answer_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def cofaithfulqa_record_to_item(
    record: Dict[str, Any],
    subset: Optional[str] = None,
    index: Optional[int] = None,
) -> Item:
    """Convert a CoFaithfulQA row into a FlashRAG ``Item``.

    Maps ``answers`` -> ``golden_answers`` (context-supported answers),
    ``parametric_answer`` -> ``memory_answers`` (conflicting parametric memory answers),
    and preserves ``context`` alongside subset metadata.
    """
    if not isinstance(record, dict):
        raise TypeError(f"Expected dict record, got {type(record).__name__}")
    if "question" not in record:
        raise KeyError("CoFaithfulQA record is missing required field 'question'.")

    if "golden_answers" in record:
        golden_answers = _normalize_answer_list(record["golden_answers"])
    elif "answers" in record:
        golden_answers = _normalize_answer_list(record["answers"])
    else:
        raise KeyError(
            "CoFaithfulQA record is missing required field 'answers' (or 'golden_answers')."
        )

    existing_metadata = record.get("metadata")
    metadata: Dict[str, Any] = dict(existing_metadata) if isinstance(existing_metadata, dict) else {}

    if "memory_answers" in record:
        memory_answers = _normalize_answer_list(record["memory_answers"])
        raw_parametric = record.get("parametric_answer", metadata.get("parametric_answer"))
        if raw_parametric is None and len(memory_answers) == 1:
            raw_parametric = memory_answers[0]
    elif "parametric_answer" in record:
        raw_parametric = record["parametric_answer"]
        memory_answers = _normalize_answer_list(raw_parametric)
    elif "memory_answers" in metadata:
        memory_answers = _normalize_answer_list(metadata["memory_answers"])
        raw_parametric = metadata.get("parametric_answer")
    elif "parametric_answer" in metadata:
        raw_parametric = metadata["parametric_answer"]
        memory_answers = _normalize_answer_list(raw_parametric)
    else:
        raw_parametric = None
        memory_answers = []

    if "context" in record and record["context"] is not None:
        context = str(record["context"])
    elif metadata.get("context") is not None:
        context = str(metadata["context"])
    else:
        context = ""

    resolved_subset = subset if subset is not None else metadata.get("subset")
    metadata.setdefault("dataset", "cofaithfulqa")
    if resolved_subset is not None:
        metadata["subset"] = resolved_subset
    if raw_parametric is not None:
        metadata["parametric_answer"] = raw_parametric
    if "parametric_answer_freq" in record and record["parametric_answer_freq"] is not None:
        metadata["parametric_answer_freq"] = record["parametric_answer_freq"]

    if record.get("id") is not None:
        item_id: Optional[str] = str(record["id"])
    elif resolved_subset is not None and index is not None:
        item_id = f"{resolved_subset}_{index}"
    elif index is not None:
        item_id = str(index)
    else:
        item_id = None

    item_dict: Dict[str, Any] = {
        "id": item_id,
        "question": record["question"],
        "golden_answers": golden_answers,
        "memory_answers": memory_answers,
        "context": context,
        "metadata": metadata,
    }
    if "choices" in record:
        item_dict["choices"] = list(record["choices"])
    if "output" in record and isinstance(record["output"], dict):
        item_dict["output"] = dict(record["output"])

    return Item(item_dict)


def _read_cofaithfulqa_file(path: Path) -> List[Dict[str, Any]]:
    """Read a CoFaithfulQA JSONL or JSON-array file using strict LF line splitting.

    Strict ``newline="\\n"`` prevents embedded Unicode line breaks such as ``U+0085``
    (NEL) in ``TriviaQA-web_kc.jsonl`` from splitting valid JSON records.
    """
    with open(path, "r", encoding="utf-8", newline="\n") as fh:
        first_char = ""
        if path.suffix.lower() == ".json":
            first_char = fh.read(1)
            while first_char and first_char.isspace():
                first_char = fh.read(1)
            fh.seek(0)

        if first_char == "[":
            loaded = json.load(fh)
            if not isinstance(loaded, list):
                raise ValueError(f"Expected a JSON array in {path}")
            return loaded

        records: List[Dict[str, Any]] = []
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Failed to parse JSON on line {line_num} of {path}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_num} of {path}, got {type(record).__name__}"
                )
            records.append(record)
        return records


def _discover_local_subset_files(directory: Path, split: str = COFAITHFULQA_DEFAULT_SPLIT) -> Dict[str, Path]:
    discovered: Dict[str, Path] = {}

    for entry in sorted(directory.iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in (".jsonl", ".json"):
            continue
        key = _strip_subset_suffixes(entry.name)
        canonical = _SUBSET_ALIASES.get(key)
        if canonical is None:
            continue
        if canonical in discovered:
            raise ValueError(
                f"Multiple files matched CoFaithfulQA subset {canonical!r} in {directory}: "
                f"{discovered[canonical].name} and {entry.name}"
            )
        discovered[canonical] = entry

    for entry in sorted(directory.iterdir()):
        if not entry.is_dir():
            continue
        canonical = _SUBSET_ALIASES.get(_strip_subset_suffixes(entry.name))
        if canonical is None or canonical in discovered:
            continue
        for ext in (".jsonl", ".json"):
            candidate = entry / f"{split}{ext}"
            if candidate.is_file():
                discovered[canonical] = candidate
                break

    ordered = {name: discovered[name] for name in COFAITHFULQA_SUBSETS if name in discovered}
    return ordered


def _load_subset_rows_from_hf(
    subset: str,
    dataset_id: str,
    revision: str,
    split: str,
    **load_dataset_kwargs: Any,
) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as datasets_exc:
        if split != COFAITHFULQA_DEFAULT_SPLIT or load_dataset_kwargs:
            raise ImportError(
                "Loading CoFaithfulQA from Hugging Face requires the `datasets` package. "
                "Install it with `pip install datasets`."
            ) from datasets_exc
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as hub_exc:
            raise ImportError(
                "Loading CoFaithfulQA from Hugging Face requires `datasets` or `huggingface_hub`. "
                "Install them with `pip install datasets`."
            ) from hub_exc

        filename = COFAITHFULQA_SUBSET_FILES[subset]
        local_path = hf_hub_download(
            repo_id=dataset_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
        )
        return _read_cofaithfulqa_file(Path(local_path))

    hf_dataset = load_dataset(
        dataset_id,
        subset,
        split=split,
        revision=revision,
        **load_dataset_kwargs,
    )
    return [dict(row) for row in hf_dataset]


def _apply_sampling(
    items: List[Item],
    sample_num: Optional[int],
    random_sample: bool,
) -> List[Item]:
    if sample_num is None:
        return items
    sample_num = int(sample_num)
    if sample_num < 0:
        raise ValueError("`sample_num` must be non-negative.")
    if random_sample:
        return random.sample(items, min(sample_num, len(items)))
    return items[:sample_num]


def _build_dataset(
    items: List[Item],
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dataset:
    dataset_config = config if config is not None else {"dataset_name": dataset_name}
    return Dataset(config=dataset_config, data=items)


def load_cofaithfulqa(
    subsets: Optional[Union[str, Sequence[str]]] = None,
    data_path: Optional[Union[str, Path]] = None,
    split: str = COFAITHFULQA_DEFAULT_SPLIT,
    revision: str = COFAITHFULQA_HF_REVISION,
    dataset_id: str = COFAITHFULQA_HF_DATASET,
    config: Optional[Dict[str, Any]] = None,
    sample_num: Optional[int] = None,
    random_sample: bool = False,
    combine: bool = False,
    **load_dataset_kwargs: Any,
) -> Union[Dict[str, Dataset], Dataset]:
    """Load CoFaithfulQA subsets from local JSONL files or Hugging Face into FlashRAG ``Dataset`` objects.

    Args:
        subsets: Optional subset name or sequence of subset names from
            ``("hotpotqa", "natural_questions", "newsqa", "searchqa", "squad", "triviaqa")``
            (aliases such as ``"HotpotQA"``, ``"NaturalQuestionsShort"``, ``"TriviaQA-web"``
            are accepted). Defaults to all 6 canonical subsets on Hugging Face or all
            discovered subsets in a local directory.
        data_path: Optional path to a local CoFaithfulQA JSONL/JSON file or directory of
            per-subset files. When ``None``, loads from ``chengpingan/CoFaithfulQA`` at the
            pinned commit ``revision``.
        split: Dataset split to load (default: ``"test"``).
        revision: Pinned Hugging Face dataset revision.
        dataset_id: Hugging Face dataset repository ID.
        config: Optional FlashRAG config dict/object attached to created ``Dataset`` instances.
        sample_num: Optional per-subset sample cap.
        random_sample: If True and ``sample_num`` is set, sample randomly without replacement.
        combine: If True, merge all loaded subsets into a single ``Dataset`` (each ``Item``
            retains ``metadata["subset"]`` for subset-aware macro aggregation).
        **load_dataset_kwargs: Extra keyword arguments forwarded to ``datasets.load_dataset``.

    Returns:
        ``Dict[str, Dataset]`` mapping canonical subset name to ``Dataset`` (or a single
        combined ``Dataset`` when ``combine=True``).
    """
    requested_subsets = _normalize_subsets(subsets)
    subset_datasets: Dict[str, Dataset] = {}

    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"CoFaithfulQA data path not found: {path}")

        if path.is_file():
            if requested_subsets is not None and len(requested_subsets) > 1:
                raise ValueError(
                    f"Cannot load multiple CoFaithfulQA subsets ({requested_subsets}) from a "
                    f"single file ({path}). Provide a directory containing per-subset JSONL "
                    "files or request a single subset."
                )
            subset_name = (
                requested_subsets[0]
                if requested_subsets is not None
                else _infer_subset_from_path(path)
            )
            rows = _read_cofaithfulqa_file(path)
            items = [
                cofaithfulqa_record_to_item(row, subset=subset_name, index=idx)
                for idx, row in enumerate(rows)
            ]
            items = _apply_sampling(items, sample_num=sample_num, random_sample=random_sample)
            subset_datasets[subset_name] = _build_dataset(
                items, dataset_name=f"cofaithfulqa_{subset_name}", config=config
            )
        elif path.is_dir():
            discovered = _discover_local_subset_files(path, split=split)
            if requested_subsets is not None:
                missing = [s for s in requested_subsets if s not in discovered]
                if missing:
                    raise FileNotFoundError(
                        f"CoFaithfulQA subset(s) {missing} not found in directory {path}. "
                        f"Found: {list(discovered.keys())}"
                    )
                target_subsets = requested_subsets
            else:
                if not discovered:
                    raise FileNotFoundError(
                        f"No CoFaithfulQA subset JSONL/JSON files found in directory {path}."
                    )
                target_subsets = list(discovered.keys())

            for subset_name in target_subsets:
                rows = _read_cofaithfulqa_file(discovered[subset_name])
                items = [
                    cofaithfulqa_record_to_item(row, subset=subset_name, index=idx)
                    for idx, row in enumerate(rows)
                ]
                items = _apply_sampling(items, sample_num=sample_num, random_sample=random_sample)
                subset_datasets[subset_name] = _build_dataset(
                    items, dataset_name=f"cofaithfulqa_{subset_name}", config=config
                )
        else:
            raise FileNotFoundError(f"Unsupported CoFaithfulQA data path: {path}")
    else:
        target_subsets = requested_subsets if requested_subsets is not None else list(COFAITHFULQA_SUBSETS)
        for subset_name in target_subsets:
            rows = _load_subset_rows_from_hf(
                subset=subset_name,
                dataset_id=dataset_id,
                revision=revision,
                split=split,
                **load_dataset_kwargs,
            )
            items = [
                cofaithfulqa_record_to_item(row, subset=subset_name, index=idx)
                for idx, row in enumerate(rows)
            ]
            items = _apply_sampling(items, sample_num=sample_num, random_sample=random_sample)
            subset_datasets[subset_name] = _build_dataset(
                items, dataset_name=f"cofaithfulqa_{subset_name}", config=config
            )

    if combine:
        combined_items: List[Item] = []
        for ds in subset_datasets.values():
            combined_items.extend(ds.data)
        return _build_dataset(combined_items, dataset_name="cofaithfulqa", config=config)

    return subset_datasets


def load_cofaithfulqa_subset(
    subset: str,
    data_path: Optional[Union[str, Path]] = None,
    split: str = COFAITHFULQA_DEFAULT_SPLIT,
    revision: str = COFAITHFULQA_HF_REVISION,
    dataset_id: str = COFAITHFULQA_HF_DATASET,
    config: Optional[Dict[str, Any]] = None,
    sample_num: Optional[int] = None,
    random_sample: bool = False,
    **load_dataset_kwargs: Any,
) -> Dataset:
    """Load a single CoFaithfulQA subset into a FlashRAG ``Dataset``."""
    canonical = resolve_cofaithfulqa_subset(subset)
    loaded = load_cofaithfulqa(
        subsets=[canonical],
        data_path=data_path,
        split=split,
        revision=revision,
        dataset_id=dataset_id,
        config=config,
        sample_num=sample_num,
        random_sample=random_sample,
        combine=False,
        **load_dataset_kwargs,
    )
    return loaded[canonical]
