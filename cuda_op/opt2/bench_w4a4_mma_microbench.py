"""Compile and run w4a4_mma_microbench.cu on RTX 6000D (CUDA_VISIBLE_DEVICES=3).

Writes pipeline/runs/microbench/microbench_<timestamp>.json and prints a summary.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

GPU_INDEX = "3"
REQUIRED_NAME_SUBSTR = "6000D"
ARCH_VARIANTS = {
    "sm_120": ["-gencode", "arch=compute_120,code=sm_120"],
    "sm_120a": ["-gencode", "arch=compute_120a,code=sm_120a"],
}

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "w4a4_mma_microbench.cu"
BUILD_DIR = REPO / "pipeline" / "build" / "w4a4_mma_microbench"
OUT_DIR = REPO / "pipeline" / "runs" / "microbench"


def find_nvcc() -> str:
    candidate = Path("/usr/local/cuda/bin/nvcc")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("nvcc")
    if not found:
        raise SystemExit("nvcc not found")
    return found


def gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = GPU_INDEX
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


def verify_device(env: dict[str, str]) -> str:
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES, so query the physical index explicitly.
    out = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            GPU_INDEX,
            "--query-gpu=index,name,compute_cap,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if REQUIRED_NAME_SUBSTR not in out:
        raise SystemExit(f"GPU {GPU_INDEX} is not an RTX 6000D: {out}")
    print(f"[device] {out}", file=sys.stderr)
    return out


def compile_variant(nvcc: str, name: str, gencode: list[str]) -> dict:
    out_dir = BUILD_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = out_dir / "w4a4_mma_microbench"
    cmd = [nvcc, "-O3", "-std=c++17", "-lineinfo", *gencode, str(SOURCE), "-o", str(binary)]
    print(f"[compile] {name}: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    result = {
        "variant": name,
        "gencode": gencode[1],
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "ok": proc.returncode == 0,
        "stderr_tail": proc.stderr.strip().splitlines()[-20:],
        "binary": str(binary) if proc.returncode == 0 else None,
    }
    print(f"[compile] {name}: {'ok' if result['ok'] else 'FAILED'}", file=sys.stderr)
    return result


def run_binary(binary: str, env: dict[str, str]) -> dict:
    proc = subprocess.run([binary], env=env, capture_output=True, text=True)
    for line in proc.stderr.splitlines():
        print(line, file=sys.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"benchmark exited with {proc.returncode}")
    return json.loads(proc.stdout)


def summarize(data: dict) -> None:
    layout = data["layout"]
    mma = data["mma_throughput"]
    print("")
    print(f"device       : {data['device']['name']} sm_{data['device']['cc'].replace('.', '')}")
    print(
        f"s4 layout    : pass={layout['pass']} mismatches={layout['mismatches']} "
        f"control_mismatches={layout['control_mismatches']} (of {layout['tiles'] * 128} outputs)"
    )
    print(
        f"MMA TOPS     : s4={mma['s4_m16n8k64']['tops']:.1f}  s8={mma['s8_m16n8k32']['tops']:.1f}  "
        f"f16={mma['f16_m16n8k16_f32acc']['tops']:.1f}"
    )
    print(
        f"ratios       : s4/s8={mma['ratio_s4_over_s8']:.3f}  s4/f16={mma['ratio_s4_over_f16']:.3f}"
    )
    print(f"dp4a GOPS    : {data['dp4a']['gops']:.1f}")
    print(f"DRAM (GB/s)  : theoretical={data['device']['theoretical_bw_gbps']:.1f}")
    print(f"  {'shape':<14}{'bytes':>12}{'warm':>10}{'cold':>10}")
    for row in data["dram_read"]:
        print(f"  {row['name']:<14}{row['bytes']:>12}{row['warm_gbps']:>10.1f}{row['cold_gbps']:>10.1f}")


def main() -> int:
    env = gpu_env()
    device_line = verify_device(env)
    nvcc = find_nvcc()

    compiles = [compile_variant(nvcc, name, flags) for name, flags in ARCH_VARIANTS.items()]
    ok_builds = [c for c in compiles if c["ok"]]
    if not ok_builds:
        raise SystemExit("no variant compiled; see compile records in stderr")

    run_variant = ok_builds[0]
    data = run_binary(run_variant["binary"], env)
    if REQUIRED_NAME_SUBSTR not in data["device"]["name"]:
        raise SystemExit(f"CUDA device reported {data['device']['name']!r}, expected a 6000D")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    record = {
        "timestamp": stamp,
        "gpu_index": GPU_INDEX,
        "nvidia_smi": device_line,
        "nvcc": nvcc,
        "compiles": compiles,
        "ran_variant": run_variant["variant"],
        "result": data,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"microbench_{stamp}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")

    summarize(data)
    print(f"\ncompile      : " + ", ".join(f"{c['variant']}={'ok' if c['ok'] else 'FAIL'}" for c in compiles))
    print(f"ran          : {run_variant['variant']}")
    print(f"json         : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
