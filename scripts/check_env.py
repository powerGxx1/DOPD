from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_import(name: str) -> bool:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        print(f"{name}: OK ({version})")
        return True
    except Exception as exc:
        print(f"{name}: FAIL ({type(exc).__name__}: {exc})")
        return False


def main() -> None:
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"torch_abi={torch._C._GLIBCXX_USE_CXX11_ABI}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    checks = [check_import(name) for name in [
        "transformers",
        "trl",
        "peft",
        "datasets",
        "accelerate",
        "flash_attn",
    ]]
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
