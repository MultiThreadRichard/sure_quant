"""Runtime buffer footprint of W4A4IntLinear for sym and asym layers (CUDA_VISIBLE_DEVICES=3).

Builds one module per shape from random artifact-shaped states and sums the registered buffers. The old
asym layout kept the zero-point times scale as fp32 [N,K/128]; that cost is reported analytically.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from component.w4a4_int_linear import W4A4IntLinear  # noqa: E402

SHAPES = {"qkvo": (4096, 4096), "gate_up": (11008, 4096), "down": (4096, 11008)}
TOKENS = 600


def _state(n: int, k: int, asym: bool, device: torch.device) -> dict:
    nb = k // 128
    state = {
        "in_features": k,
        "out_features": n,
        "act_clip": 0.9,
        "act_signs": torch.ones(nb, 128),
        "act_ang": torch.zeros(nb, 448, 2),
        "packed_weight": torch.randint(0, 256, (n, k // 2), dtype=torch.uint8),
        "weight_scale": torch.rand(n, nb) * 0.01 + 0.001,
    }
    if asym:
        state["weight_zero"] = torch.randint(-8, 8, (n, nb), dtype=torch.int8)
    return state


def main() -> None:
    device = torch.device("cuda")
    rows = {}
    for name, (n, k) in SHAPES.items():
        nb = k // 128
        for asym in (False, True):
            module = W4A4IntLinear(_state(n, k, asym, device), None, device=device)
            total = sum(b.numel() * b.element_size() for b in module.buffers())
            rows[f"{name}_{'asym' if asym else 'sym'}"] = {"N": n, "K": k, "weight_buffer_bytes": total}
        old_zero = n * nb * 4
        rows[f"{name}_asym"]["old_fp32_zero_bytes"] = old_zero
        rows[f"{name}_asym"]["old_weight_buffer_bytes"] = rows[f"{name}_asym"]["weight_buffer_bytes"] - n * nb + old_zero
        rows[f"{name}_asym"]["act_ws_bytes_per_call_int16"] = TOKENS * (k // 32) * 2
        rows[f"{name}_asym"]["act_ws_bytes_per_call_int32_old"] = TOKENS * (k // 32) * 4
    for key, row in rows.items():
        extra = ""
        if "old_weight_buffer_bytes" in row:
            extra = f"  (old layout {row['old_weight_buffer_bytes']:,} B)"
        print(f"{key:<16} N={row['N']:<6} K={row['K']:<6} buffers {row['weight_buffer_bytes']:,} B{extra}", flush=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / "runs" / "dev" / "w4a4_v2" / "probe" / f"memory_footprint_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print("json", out, flush=True)


if __name__ == "__main__":
    main()
