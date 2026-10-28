from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import concatenate_datasets

from .config import DataConfig
from .data import load_eval_data, load_training_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-datasets", nargs="*", default=None)
    parser.add_argument("--eval-datasets", nargs="*", default=None)
    parser.add_argument("--train-size", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = DataConfig(seed=args.seed)
    if args.train_datasets:
        config.train_datasets = tuple(args.train_datasets)
        config.max_train_samples = args.train_size
        dataset = load_training_data(config)
    elif args.eval_datasets:
        config.eval_datasets = tuple(args.eval_datasets)
        config.max_eval_samples = -1
        dataset = load_eval_data(config)
    else:
        raise SystemExit("Either --train-datasets or --eval-datasets must be provided.")

    write_manifest(dataset, args.output)


def write_manifest(dataset, output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(dataset):
            payload = {
                "index": idx,
                "id": row.get("id", f"sample/{idx}"),
                "dataset": row["dataset"],
                "question_hash": _sha256(row["question"]),
                "answer_hash": _sha256(row["answer"]),
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
