"""Prefill GEMM profile: w4a4_gemm_tc_sm120 (s8 MMA) vs w4a16_gemm_sm120 (f16 path), CUDA_VISIBLE_DEVICES=3.

Same timing protocol as w4a4_gemv_timing.py: 512 MiB flush outside the timed region, one CUDA Graph
replay per rep, cudaEvent timing, median of REPS. Reports time and effective TOPS (2*M*N*K / t).
The two paths use different weight layouts (w4a4: [N,K/2] with per-[N,K/128] fp16 scale; w4a16:
[K,N/2] with per-[K,N/128] fp32 scale), so both get random bytes of the same packed size; timing does
not depend on the values.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import torch

from bench.w4a4_gemv_timing import REPS, time_graph
from component import cuda_ext
from component import w4a4_int_ops as ops

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {"lang_qkvo": (4096, 4096), "lang_gate_up": (11008, 4096), "lang_down": (4096, 11008)}
MS = (64, 200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asym", action="store_true")
    asym = parser.parse_args().asym
    dev = torch.device("cuda:0")
    print("device", torch.cuda.get_device_name(0), flush=True)
    flush = torch.empty(512 * 2**20, dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(0)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {}
    for name, (N, K) in SHAPES.items():
        nb = K // 128
        packed4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
        scale4 = (torch.rand(N, nb, generator=gen) * 0.01 + 0.001).half().to(dev).contiguous()
        zero4 = torch.randint(-8, 8, (N, nb), dtype=torch.int8, device=dev).contiguous() if asym else None
        packed16 = torch.randint(0, 256, (K, N // 2), dtype=torch.uint8, device=dev)
        scale16 = (torch.rand(K, N // 128, generator=gen) * 0.01 + 0.001).float().to(dev).contiguous()
        for M in MS:
            x = torch.randn(M, K, generator=gen).to(dev).half()
            q, s, ws = ops.act_quant_int4(x, torch.ones(nb, 128, device=dev),
                                          ops.theta_to_ang(torch.zeros(nb, 448, device=dev)))
            t4 = time_graph(lambda: ops.w4a4_gemm(q, s, ws, packed4, scale4, zero4), flush)
            t16 = time_graph(lambda: cuda_ext.w4a16_gemm(x, packed16, scale16), flush)
            flops = 2.0 * M * N * K
            row = {
                "N": N, "K": K, "M": M,
                "w4a4_s8_us": t4, "w4a4_tops": flops / (t4 * 1e-6) / 1e12,
                "w4a16_f16_us": t16, "w4a16_tops": flops / (t16 * 1e-6) / 1e12,
                "speedup_s8_over_f16": t16 / t4,
            }
            results[f"{name}_M{M}"] = row
            print(f"{name:<14} N={N:<6} K={K:<6} M={M:<4} "
                  f"s8 {t4:9.1f} us ({row['w4a4_tops']:6.1f} TOPS)  "
                  f"f16 {t16:9.1f} us ({row['w4a16_tops']:6.1f} TOPS)  "
                  f"s8/f16 speedup {row['speedup_s8_over_f16']:.2f}x", flush=True)
    out = ROOT / "runs" / "dev" / "w4a4_v2" / "probe" / f"w4a4_gemm_vs_f16_{stamp}.json"
    out.write_text(json.dumps({"reps": REPS, "results": results}, indent=2) + "\n")
    print("json", out, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()
