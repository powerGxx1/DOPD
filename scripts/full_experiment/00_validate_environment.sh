#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/common.sh"

python scripts/check_env.py
python -m pytest -q
python -m pip check
nvidia-smi

python - <<'PY'
import torch
import flash_attn
from flash_attn import flash_attn_func

assert torch.__version__ == "2.7.0+cu128", torch.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert torch.cuda.is_available(), "CUDA must be visible for formal runs"
assert torch._C._GLIBCXX_USE_CXX11_ABI is True
assert flash_attn.__version__ == "2.8.3.post1", flash_attn.__version__
q = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.float16)
k = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.float16)
v = torch.randn(2, 128, 8, 64, device="cuda", dtype=torch.float16)
out = flash_attn_func(q, k, v, dropout_p=0.0, causal=True)
torch.cuda.synchronize()
assert out.shape == q.shape, out.shape
print("完整实验环境检查通过")
PY
