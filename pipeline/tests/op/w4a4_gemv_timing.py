"""Cold-cache timing of w4a4_gemv_stream_sm120 per lang decode shape (CUDA_VISIBLE_DEVICES=3).

Each rep: 512 MiB fill (flushes the 117 MB L2, not timed), then one CUDA Graph replay of the GEMV
timed with cudaEvents. The graph holds only the GEMV, so launch overhead is replayed, not re-issued.
Bytes counted per launch = packed weight + fp16 block scales (the same bytes the ceiling measures).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import torch

from component import w4a4_int_ops as ops
from component import w4a4_int_ref as ref

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {"lang_qkvo": (4096, 4096), "lang_gate_up": (11008, 4096), "lang_down": (4096, 11008)}
CEILING_GBPS = {"lang_qkvo": 528.0, "lang_gate_up": 709.5, "lang_down": 709.5}
MS = (1, 4, 8)
REPS = 30


def time_graph(fn, flush: torch.Tensor) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for rep in range(REPS):
        flush.fill_(rep & 0xFF)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asym", action="store_true")
    asym = parser.parse_args().asym
    dev = torch.device("cuda:0")
    print("device", torch.cuda.get_device_name(0), flush=True)
    flush = torch.empty(512 * 2**20, dtype=torch.uint8, device=dev)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {}
    for name, (N, K) in SHAPES.items():
        nb = K // 128
        gen = torch.Generator(device="cpu").manual_seed(0)
        signs = (torch.randint(0, 2, (nb, 128), generator=gen) * 2 - 1).float().to(dev)
        theta = (torch.randn(nb, 448, generator=gen) * 0.5).float().to(dev)
        ang = ops.theta_to_ang(theta)
        w = torch.randn(N, K, generator=gen).to(dev) * 0.02
        if asym:
            qw, sw, zw = ref.quantize_weight_asym(w, signs, theta)
            zero = zw.to(torch.int8).contiguous()
        else:
            qw, sw = ref.quantize_weight(w, signs, theta)
            zero = None
        packed, scale = ref.pack_offset_int4(qw), sw.contiguous()
        nbytes = packed.numel() + scale.numel() * 2 + (zero.numel() if asym else 0)
        for M in MS:
            x = torch.randn(M, K, generator=gen).to(dev).half()
            q, s, _ = ops.act_quant_int4(x, signs, ang)
            median_us = time_graph(lambda: ops.w4a4_gemv(q, s, packed, scale, zero), flush)
            gbps = nbytes / (median_us * 1e-6) / 1e9
            pct = 100.0 * gbps / CEILING_GBPS[name]
            key = f"{name}_M{M}"
            results[key] = {
                "N": N, "K": K, "M": M, "bytes": nbytes,
                "median_us": median_us, "gbps_cold": gbps,
                "ceiling_gbps": CEILING_GBPS[name], "pct_of_ceiling": pct,
            }
            print(f"{name:<14} N={N:<6} K={K:<6} M={M}: median {median_us:8.1f} us  "
                  f"{gbps:7.1f} GB/s  {pct:5.1f}% of cold ceiling", flush=True)
    out = ROOT / "runs" / "dev" / "w4a4_v2" / "probe" / f"w4a4_gemv_graph_{stamp}.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print("json", out, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()
