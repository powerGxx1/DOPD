from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    plot_metrics(Path(args.metrics), Path(args.out_dir) if args.out_dir else None)


def plot_metrics(metrics_path: Path, out_dir: Path | None = None) -> None:
    out_dir = out_dir or metrics_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No metrics found in {metrics_path}")
    df = pd.DataFrame(rows)
    _line(df, "loss", out_dir / "training_loss.png")
    if "reward" in df:
        _line(df, "reward", out_dir / "reward.png")
    if "mean_js" in df:
        _line(df, "mean_js", out_dir / "average_js.png")
    if "active_fraction" in df:
        _line(df, "active_fraction", out_dir / "active_fraction.png")


def _line(df: pd.DataFrame, y: str, path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(df["step"], df[y])
    plt.xlabel("step")
    plt.ylabel(y)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
