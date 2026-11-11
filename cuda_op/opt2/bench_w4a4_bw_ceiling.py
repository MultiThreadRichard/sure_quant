"""Compile and run w4a4_bw_ceiling.cu on RTX 6000D (CUDA_VISIBLE_DEVICES=3).

Steps:
  1. Verify the physical GPU 3 is the RTX 6000D.
  2. Compile the benchmark into pipeline/build/w4a4_bw_ceiling/.
  3. Try ncu once (one trial launch). Record the result. The cudaEvent + CUDA Graph timing
     path is used unless ncu is usable, which this wrapper does not implement.
  4. Run the sweep. Writes:
       pipeline/runs/dev/bw_ceiling_<timestamp>.json
       pipeline/runs/dev/bw_ceiling_<timestamp>.log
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
NVCC_ARCH = ["-gencode", "arch=compute_120,code=sm_120"]
NCU_BIN = "/usr/local/cuda/bin/ncu"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "w4a4_bw_ceiling.cu"
BUILD_DIR = REPO / "pipeline" / "build" / "w4a4_bw_ceiling"
OUT_DIR = REPO / "pipeline" / "runs" / "dev"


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
        ["nvidia-smi", "-i", GPU_INDEX, "--query-gpu=index,name,compute_cap,memory.used,utilization.gpu",
         "--format=csv,noheader"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    if REQUIRED_NAME_SUBSTR not in out:
        raise SystemExit(f"GPU {GPU_INDEX} is not the RTX 6000D: {out}")
    return out


def compile_bench(nvcc: str, env: dict[str, str], log) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    binary = BUILD_DIR / "w4a4_bw_ceiling"
    cmd = [nvcc, "-O3", "-std=c++17", *NVCC_ARCH, "-o", str(binary), str(SOURCE)]
    log.write(f"[build] {' '.join(cmd)}\n")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log.write(res.stdout + res.stderr)
    if res.returncode != 0:
        raise SystemExit(f"nvcc failed (see log)")
    return binary


def ncu_trial(binary: Path, env: dict[str, str], log) -> tuple[bool, str]:
    if not shutil.which(NCU_BIN) and not Path(NCU_BIN).exists():
        return False, "ncu not installed"
    cmd = [NCU_BIN, "--metrics", "gpu__time_duration.sum", "--cache-control", "all",
           "--clock-control", "none", str(binary), "--ncu-probe"]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    text = res.stdout + res.stderr
    log.write(f"[ncu-trial] {' '.join(cmd)}\n{text}\n")
    if res.returncode == 0 and "ERR_NVGPUCTRPERM" not in text:
        return True, "ok"
    if "ERR_NVGPUCTRPERM" in text:
        return False, "ERR_NVGPUCTRPERM"
    return False, f"exit {res.returncode}"


def main() -> None:
    env = gpu_env()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"bw_ceiling_{ts}.json"
    log_path = OUT_DIR / f"bw_ceiling_{ts}.log"

    with open(log_path, "w") as log:
        log.write(f"[start] {datetime.now().isoformat()}\n")
        gpu_line = verify_device(env)
        log.write(f"[gpu] {gpu_line}\n")

        nvcc = find_nvcc()
        binary = compile_bench(nvcc, env, log)

        ncu_ok, ncu_status = ncu_trial(binary, env, log)
        log.write(f"[ncu] usable={ncu_ok} status={ncu_status}\n")
        if ncu_ok:
            raise SystemExit("ncu trial succeeded, but this wrapper only implements the "
                             "cudaEvent + CUDA Graph path. Add the ncu path before running.")
        method = "cudaEvent + CUDA Graph"

        log.write(f"[run] {binary} (method: {method})\n")
        log.flush()
        res = subprocess.run([str(binary)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, timeout=3600)
        log.write(res.stderr)
        log.write(f"[run] exit={res.returncode}\n")
        if res.returncode != 0:
            raise SystemExit(f"benchmark failed with exit {res.returncode} (see {log_path})")

        data = json.loads(res.stdout)
        data["wrapper"] = {
            "timestamp": ts,
            "gpu_index": GPU_INDEX,
            "gpu": gpu_line,
            "nvcc": nvcc,
            "binary": str(binary),
            "timing_method": method,
            "ncu_trial": ncu_status,
            "log": str(log_path),
        }
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        log.write(f"[end] {datetime.now().isoformat()} json={json_path}\n")

    print(f"JSON: {json_path}")
    print(f"LOG:  {log_path}")
    print(f"{'shape':<14}{'bytes':>12}{'best cfg':>34}{'med us':>10}{'cv %':>7}{'cold GB/s':>11}")
    for s in data["shapes"]:
        b = s["best"]
        cfg = f"thr{b['threads']} bpsm{b['blocks_per_sm']} U{b['unroll']}"
        print(f"{s['name']:<14}{s['bytes']:>12}{cfg:>34}{s['median_us']:>10.2f}{s['cv_pct']:>7.2f}"
              f"{s['cold_gbps']:>11.1f}")


if __name__ == "__main__":
    sys.exit(main())
