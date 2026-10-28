#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

python - <<'PY'
import json
import os
from pathlib import Path
from datasets import load_dataset

math_configs = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

jobs = [
    {"name": "openai/gsm8k", "config": "main", "splits": ["train", "test"], "alias": "gsm8k"},
    {"name": "HuggingFaceH4/MATH-500", "config": None, "splits": ["test"], "alias": "math500"},
    {"name": "ChilleD/SVAMP", "config": None, "splits": ["test"], "alias": "svamp"},
    {"name": "EleutherAI/asdiv", "config": "asdiv", "splits": ["validation"], "alias": "asdiv"},
]

for config in math_configs:
    jobs.append({
        "name": "EleutherAI/hendrycks_math",
        "config": config,
        "splits": ["train", "test"],
        "alias": f"math/{config}",
    })

report = []
for job in jobs:
    for split in job["splits"]:
        print(f"cache dataset: {job['alias']} {job['name']} {split}")
        if job["config"] is None:
            ds = load_dataset(job["name"], split=split)
        else:
            ds = load_dataset(job["name"], job["config"], split=split)
        report.append({
            "alias": job["alias"],
            "name": job["name"],
            "config": job["config"],
            "split": split,
            "num_rows": len(ds),
            "columns": list(ds.column_names),
        })

out = Path(os.environ["MANIFEST_DIR"]) / "dataset_cache_report.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {out}")
PY
