from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dopd_matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml


FIGURE_NAMES = {
    "training_curve": "figure1_training_curve.png",
    "average_js": "figure2_average_js.png",
    "token_heatmap": "figure3_token_heatmap.png",
    "js_histogram": "figure4_js_histogram.png",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--tables-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--figures", nargs="+", default=list(FIGURE_NAMES))
    args = parser.parse_args()
    make_figures(
        runs_dir=Path(args.runs_dir),
        tables_dir=Path(args.tables_dir),
        output_dir=Path(args.output_dir),
        figures=args.figures,
    )


def make_figures(runs_dir: Path, tables_dir: Path, output_dir: Path, figures: Iterable[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = list(figures)
    unknown = sorted(set(requested) - set(FIGURE_NAMES))
    if unknown:
        raise ValueError(f"Unknown figures requested: {unknown}")

    metrics = _collect_metrics(runs_dir)
    token_stats = _collect_token_stats(runs_dir)

    for figure in requested:
        if figure == "training_curve":
            _plot_training_curve(metrics, output_dir / FIGURE_NAMES[figure])
        elif figure == "average_js":
            _plot_average_js(metrics, output_dir / FIGURE_NAMES[figure])
        elif figure == "token_heatmap":
            _plot_token_heatmap(token_stats, output_dir / FIGURE_NAMES[figure])
        elif figure == "js_histogram":
            _plot_js_histogram(token_stats, output_dir / FIGURE_NAMES[figure])

    manifest = {
        "runs_dir": str(runs_dir),
        "tables_dir": str(tables_dir),
        "figures": {name: FIGURE_NAMES[name] for name in requested},
    }
    (output_dir / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _collect_metrics(runs_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for run_dir in sorted(runs_dir.glob("*")):
        if not run_dir.is_dir():
            continue
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue
        config = _read_config(run_dir / "resolved_config.yaml")
        base = _run_metadata(run_dir, config)
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                rows.append({**base, **payload})
    return pd.DataFrame(rows)


def _collect_token_stats(runs_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for run_dir in sorted(runs_dir.glob("*")):
        if not run_dir.is_dir():
            continue
        stats_path = run_dir / "token_stats" / "token_weights.jsonl"
        if not stats_path.exists():
            continue
        config = _read_config(run_dir / "resolved_config.yaml")
        base = _run_metadata(run_dir, config)
        with stats_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                for idx, weight in enumerate(payload.get("weights", [])):
                    rows.append(
                        {
                            **base,
                            "step": payload.get("step"),
                            "token_index": idx,
                            "weight": weight,
                            "js": _indexed(payload.get("js", []), idx),
                            "kl": _indexed(payload.get("kl", []), idx),
                        }
                    )
    return pd.DataFrame(rows)


def _plot_training_curve(df: pd.DataFrame, output_path: Path) -> None:
    required = {"method", "step", "train_loss"}
    _require_columns(df, required, "training_curve")
    plt.figure(figsize=(9, 5))
    grouped = df.groupby(["method", "step"], as_index=False)["train_loss"].mean()
    for method, part in grouped.groupby("method"):
        part = part.sort_values("step")
        plt.plot(part["step"], part["train_loss"], label=method)
    plt.xlabel("Training step")
    plt.ylabel("Mean training loss")
    plt.title("Training loss by method")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_average_js(df: pd.DataFrame, output_path: Path) -> None:
    required = {"method", "step", "mean_js"}
    _require_columns(df, required, "average_js")
    filtered = df[df["mean_js"].notna()]
    if filtered.empty:
        raise RuntimeError("average_js requires non-empty mean_js values from DOPD/OPD runs.")
    plt.figure(figsize=(9, 5))
    grouped = filtered.groupby(["method", "step"], as_index=False)["mean_js"].mean()
    for method, part in grouped.groupby("method"):
        part = part.sort_values("step")
        plt.plot(part["step"], part["mean_js"], label=method)
    plt.xlabel("Training step")
    plt.ylabel("Mean token JS")
    plt.title("Average token JS divergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_token_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    required = {"run_id", "step", "token_index", "kl", "js", "weight"}
    _require_columns(df, required, "token_heatmap")
    sample = df.sort_values(["run_id", "step", "token_index"]).groupby(["run_id", "step"], as_index=False).head(80)
    first_run = sample["run_id"].iloc[0]
    first_step = sample[sample["run_id"] == first_run]["step"].iloc[0]
    sample = sample[(sample["run_id"] == first_run) & (sample["step"] == first_step)].sort_values("token_index")
    matrix = sample[["kl", "js", "weight"]].T.to_numpy(dtype=float)
    plt.figure(figsize=(12, 3.5))
    plt.imshow(matrix, aspect="auto", interpolation="nearest")
    plt.yticks([0, 1, 2], ["KL", "JS", "Weight"])
    plt.xlabel("Generated token index")
    plt.title(f"Token-level divergence and DOPD weights: {first_run}, step {first_step}")
    plt.colorbar(label="value")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_js_histogram(df: pd.DataFrame, output_path: Path) -> None:
    required = {"js", "weight"}
    _require_columns(df, required, "js_histogram")
    filtered = df[df["js"].notna() & df["weight"].notna()]
    if filtered.empty:
        raise RuntimeError("js_histogram requires token JS and weight records.")
    plt.figure(figsize=(9, 5))
    plt.hist(filtered["js"], bins=50, alpha=0.65, label="JS")
    plt.hist(filtered["weight"], bins=50, alpha=0.45, label="Weight")
    plt.xlabel("Value")
    plt.ylabel("Token count")
    plt.title("Token JS divergence and selected weight distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _read_config(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _run_metadata(run_dir: Path, config: dict) -> dict:
    return {
        "run_id": run_dir.name,
        "method": config.get("train", {}).get("mode", ""),
        "train_size": config.get("data", {}).get("max_train_samples", ""),
        "seed": config.get("train", {}).get("seed", ""),
        "distill_method": config.get("distill", {}).get("method", ""),
        "weight_method": config.get("distill", {}).get("weight_method", ""),
        "js_threshold": config.get("distill", {}).get("js_threshold", ""),
        "topk_ratio": config.get("distill", {}).get("topk_ratio", ""),
        "reward_mode": config.get("distill", {}).get("reward_mode", ""),
    }


def _indexed(values: list, idx: int):
    if idx >= len(values):
        return None
    return values[idx]


def _require_columns(df: pd.DataFrame, columns: set[str], figure: str) -> None:
    missing = sorted(columns - set(df.columns))
    if df.empty or missing:
        raise RuntimeError(f"{figure} requires completed run outputs with columns {sorted(columns)}; missing={missing}.")


if __name__ == "__main__":
    main()
