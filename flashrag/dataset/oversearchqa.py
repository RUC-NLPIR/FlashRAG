"""Load Apple's OverSearchQA release without bundling any questions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from flashrag.dataset.dataset import Dataset

OVERSEARCHQA_REVISION = "6b6a964bde646d89c7d8efc466026fcdec1d1483"
_BASE_URL = (
    f"https://raw.githubusercontent.com/apple-aiml-research/ml-over-searching/{OVERSEARCHQA_REVISION}/data"
)
_SHA256 = {
    "AU": "e61a903f9b9cfc6dd583451fa448e02a7205e68f758bfedab9d291c16f569b1f",
    "FP": "dedd3dac10b33ab368c4be411c449b60adfaf289ff17f683718542cb23ad8c1d",
    "UC": "8f453dbad0dc3782145fefe7b4aebf2d2bc1d7856561eb46a3172f459349ebe9",
}


def load_oversearchqa(data_dir: str | Path | None = None, category: str | None = None) -> Dataset:
    """Load all categories or one of AU, FP and UC as a FlashRAG dataset.

    Pass the release's data directory for offline use. Both local and downloaded
    files must match the pinned release. Each .json file contains JSON lines.
    """
    if category is not None and category not in _SHA256:
        raise ValueError("OverSearchQA category must be AU, FP or UC")

    records = []
    for name, digest in _SHA256.items():
        if category is not None and name != category:
            continue
        if data_dir is None:
            with urlopen(f"{_BASE_URL}/{name}.json", timeout=30) as response:
                raw = response.read()
        else:
            raw = (Path(data_dir) / f"{name}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name}.json does not match OverSearchQA release {OVERSEARCHQA_REVISION}")

        for line in raw.splitlines():
            row = json.loads(line)
            # Some unanswerable questions have no reference explanation.
            answer = row["answer"]
            records.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "golden_answers": [answer] if isinstance(answer, str) else answer or [],
                    "metadata": {
                        "category": row["category"],
                        "should_abstain": row["should_abstain"],
                        "data_source": row["data_source"],
                    },
                }
            )

    return Dataset(config={"dataset_name": "oversearchqa"}, data=records)
