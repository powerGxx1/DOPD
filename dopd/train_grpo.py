from __future__ import annotations

import argparse

from .config import load_config
from .train_dopd_grpo import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo_gsm8k.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    config.train.mode = "grpo"
    config.distill.method = "vanilla_opd"
    config.distill.weight_method = "all_token"
    config.distill.coefficient = 0.0
    config.distill.reward_mode = "none"
    train(config)


if __name__ == "__main__":
    main()
