from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tables", nargs="*", default=None)
    args = parser.parse_args()
    aggregate(Path(args.runs_dir), Path(args.output_dir))


def aggregate(runs_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _collect_rows(runs_dir)
    df = pd.DataFrame(rows)
    if df.empty:
        _write_empty_tables(output_dir)
        return

    df.to_csv(output_dir / "all_eval_results.csv", index=False)
    _dataset_statistics(df, output_dir)
    _main_results(df, output_dir)
    _data_scale(df, output_dir)
    _ablation(df, output_dir, "weight_method", "table_weight_ablation.csv")
    _ablation(df, output_dir, "js_threshold", "table_threshold_ablation.csv")
    _ablation(df, output_dir, "topk_ratio", "table_topk_ablation.csv")
    _ablation(df, output_dir, "reward_mode", "table_reward_ablation.csv")
    _model_size(df, output_dir)


def _collect_rows(runs_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for run in sorted(runs_dir.glob("*")):
        if not run.is_dir():
            continue
        config = _read_config(run / "resolved_config.yaml")
        for summary in sorted((run / "eval").glob("*.summary.json")):
            payload = json.loads(summary.read_text(encoding="utf-8"))
            row = {
                "run_id": run.name,
                "dataset": payload["dataset"],
                "accuracy": payload["accuracy"],
                "total": payload["total"],
                "correct": payload["correct"],
                "method": config.get("train", {}).get("mode", ""),
                "train_size": config.get("data", {}).get("max_train_samples", ""),
                "seed": config.get("train", {}).get("seed", ""),
                "teacher": config.get("model", {}).get("teacher_name", ""),
                "student": config.get("model", {}).get("student_name", ""),
                "distill_method": config.get("distill", {}).get("method", ""),
                "weight_method": config.get("distill", {}).get("weight_method", ""),
                "js_threshold": config.get("distill", {}).get("js_threshold", ""),
                "topk_ratio": config.get("distill", {}).get("topk_ratio", ""),
                "reward_mode": config.get("distill", {}).get("reward_mode", ""),
            }
            rows.append(row)
    return rows


def _read_config(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _dataset_statistics(df: pd.DataFrame, output_dir: Path) -> None:
    stats = df.groupby("dataset", as_index=False)["total"].max()
    stats.to_csv(output_dir / "table_dataset_statistics.csv", index=False)


def _main_results(df: pd.DataFrame, output_dir: Path) -> None:
    grouped = (
        df.groupby(["method", "train_size", "dataset"])["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped["mean_std"] = grouped.apply(lambda r: f"{r['mean']:.4f}±{0.0 if pd.isna(r['std']) else r['std']:.4f}", axis=1)
    table = grouped.pivot_table(
        index=["method", "train_size"], columns="dataset", values="mean_std", aggfunc="first"
    ).reset_index()
    table.to_csv(output_dir / "table_main_results.csv", index=False)


def _data_scale(df: pd.DataFrame, output_dir: Path) -> None:
    grouped = df.groupby(["method", "train_size"])["accuracy"].mean().reset_index(name="avg_accuracy")
    grouped.to_csv(output_dir / "table_data_scale.csv", index=False)


def _ablation(df: pd.DataFrame, output_dir: Path, column: str, filename: str) -> None:
    if column not in df:
        pd.DataFrame().to_csv(output_dir / filename, index=False)
        return
    grouped = (
        df.groupby([column, "dataset"])["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped["mean_std"] = grouped.apply(lambda r: f"{r['mean']:.4f}±{0.0 if pd.isna(r['std']) else r['std']:.4f}", axis=1)
    table = grouped.pivot_table(index=[column], columns="dataset", values="mean_std", aggfunc="first").reset_index()
    table.to_csv(output_dir / filename, index=False)


def _model_size(df: pd.DataFrame, output_dir: Path) -> None:
    grouped = (
        df.groupby(["teacher", "student", "dataset"])["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped["mean_std"] = grouped.apply(lambda r: f"{r['mean']:.4f}±{0.0 if pd.isna(r['std']) else r['std']:.4f}", axis=1)
    table = grouped.pivot_table(index=["teacher", "student"], columns="dataset", values="mean_std", aggfunc="first").reset_index()
    table.to_csv(output_dir / "table_model_size_ablation.csv", index=False)


def _write_empty_tables(output_dir: Path) -> None:
    for filename in [
        "all_eval_results.csv",
        "table_dataset_statistics.csv",
        "table_main_results.csv",
        "table_data_scale.csv",
        "table_weight_ablation.csv",
        "table_threshold_ablation.csv",
        "table_topk_ablation.csv",
        "table_reward_ablation.csv",
        "table_model_size_ablation.csv",
    ]:
        pd.DataFrame().to_csv(output_dir / filename, index=False)


if __name__ == "__main__":
    main()
