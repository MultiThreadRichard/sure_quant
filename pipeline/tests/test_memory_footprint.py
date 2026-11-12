"""Device-wide GPU memory (nvidia-smi memory.used) for loading and inferring LLaVA models: fp16, W4A16 and W4A4.

The W4A4 slot is chosen with MEM_W4A4: v1 (runs/llava_w4a4_v1, label "w4a4", default) or v2
(runs/llava_w4a4_v2_asym_02, label "w4a4_v2"). The layout of the artifact decides which loader runs.

Each model runs in its own subprocess so the device-wide reading only sees that model.
Run with CUDA_VISIBLE_DEVICES set to a single GPU index; that index is used for nvidia-smi.
The summary txt is written to runs/memory/; no other files are written.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component.paths import DEFAULT_CHECKPOINT  # noqa: E402

OUT_DIR = PIPELINE_ROOT / "runs" / "memory"
RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
PROMPT = "Please describe this image."
MAX_NEW_TOKENS = 128
W4A4_ARTIFACTS = {
    "v1": ("w4a4", PIPELINE_ROOT / "runs" / "llava_w4a4_v1"),
    "v2": ("w4a4_v2", PIPELINE_ROOT / "runs" / "llava_w4a4_v2_asym_02"),
}
W4A4_VARIANT = os.environ.get("MEM_W4A4", "v1")
if W4A4_VARIANT not in W4A4_ARTIFACTS:
    raise ValueError(f"MEM_W4A4 must be one of {sorted(W4A4_ARTIFACTS)}, got {W4A4_VARIANT!r}")
W4A4_LABEL, W4A4_DIR = W4A4_ARTIFACTS[W4A4_VARIANT]
MODELS = {
    "fp16": DEFAULT_CHECKPOINT,
    "w4a16": PIPELINE_ROOT / "runs" / "llava_w4a16_v1",
    W4A4_LABEL: W4A4_DIR,
}


def _physical_index() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or not visible[0].strip().isdigit():
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to a single GPU index")
    return int(visible[0])


def _smi_used_mib(index: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.strip())


class _Sampler:
    def __init__(self, index: int, interval: float = 0.05):
        self.index = index
        self.interval = interval
        self.phase = "start"
        self.peaks: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            phase = self.phase
            used = _smi_used_mib(self.index)
            self.peaks[phase] = max(self.peaks.get(phase, 0), used)
            self.counts[phase] = self.counts.get(phase, 0) + 1
            time.sleep(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def load_fp16(checkpoint: str, device: str):
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    model = LlavaForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.float16, device_map={"": device}
    ).eval()
    return model, AutoProcessor.from_pretrained(checkpoint)


def _is_w4a4_int_artifact(model_dir: Path) -> bool:
    import torch

    from component.artifact import _artifact_path
    from component.w4a4_calibrate import LAYOUT as W4A4_INT_LAYOUT

    header = torch.load(_artifact_path(model_dir), map_location="cpu", weights_only=True, mmap=True)
    return header.get("quant", {}).get("layout") == W4A4_INT_LAYOUT


def _worker(name: str, model_dir: Path) -> None:
    import torch

    from component.data import load_image_files
    from component.inference import generate_answers, load_quantized_model, model_mode
    from component.paths import DEFAULT_INFERENCE_IMAGES
    from component.w4a4_int_inference import load_w4a4_int_llava

    index = _physical_index()
    baseline = _smi_used_mib(index)
    sampler = _Sampler(index)
    sampler.start()

    int_artifact = name != "fp16" and _is_w4a4_int_artifact(model_dir)
    sampler.phase = "load"
    start = time.time()
    if name == "fp16":
        model, processor = load_fp16(str(model_dir), device="cuda")
    elif int_artifact:
        model, processor = load_w4a4_int_llava(model_dir, device="cuda")
    else:
        model, processor = load_quantized_model(model_dir, device="cuda")
    torch.cuda.synchronize()
    load_seconds = time.time() - start
    after_load = _smi_used_mib(index)
    load_torch = {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }

    images = load_image_files([str(p) for p in DEFAULT_INFERENCE_IMAGES])
    sampler.phase = "infer"
    start = time.time()
    answers = generate_answers(model, processor, images, prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    infer_seconds = time.time() - start
    after_infer = _smi_used_mib(index)
    infer_torch = {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    sampler.stop()
    if name == "fp16":
        mode = "fp16"
    elif int_artifact:
        mode = W4A4_LABEL
    else:
        mode = model_mode(model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    released = _smi_used_mib(index)

    result = {
        "model_dir": str(model_dir),
        "mode": mode,
        "gpu_index": index,
        "baseline_mib": baseline,
        "after_load_mib": after_load,
        "load_peak_mib": sampler.peaks.get("load"),
        "infer_peak_mib": sampler.peaks.get("infer"),
        "after_infer_mib": after_infer,
        "after_release_mib": released,
        "load_torch": load_torch,
        "infer_torch": infer_torch,
        "load_seconds": load_seconds,
        "infer_seconds": infer_seconds,
        "samples": sampler.counts,
        "answers": answers,
    }
    print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


def _run_model(name: str, model_dir: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", name, str(model_dir)],
        capture_output=True,
        text=True,
        cwd=PIPELINE_ROOT,
        env=os.environ.copy(),
    )
    assert proc.returncode == 0, f"{name} worker failed:\n{proc.stderr[-4000:]}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"no RESULT line from {name} worker:\n{proc.stdout[-2000:]}"
    return json.loads(lines[-1][len("RESULT ") :])


def _summary_lines(results: dict[str, dict]) -> list[str]:
    lines = []
    for name in MODELS:
        if name not in results:
            continue
        r = results[name]
        lines.append(
            f"- {name} (mode={r['mode']}, 加载 {r['load_seconds']:.1f}s, 推理 {r['infer_seconds']:.1f}s)"
        )
        lines.append(
            f"  - nvidia-smi MiB: 加载前 {r['baseline_mib']}, 加载完成 {r['after_load_mib']}, "
            f"加载峰值 {r['load_peak_mib']}, 推理峰值 {r['infer_peak_mib']}, "
            f"推理完成 {r['after_infer_mib']}, 释放缓存后 {r['after_release_mib']}"
        )
        lt, it = r["load_torch"], r["infer_torch"]
        lines.append(
            f"  - PyTorch MiB: 加载 peak_allocated {lt['peak_allocated_mib']:.0f}, "
            f"allocated {lt['allocated_mib']:.0f}, reserved {lt['reserved_mib']:.0f}; "
            f"推理 allocated {it['allocated_mib']:.0f}, peak_allocated {it['peak_allocated_mib']:.0f}"
        )
    return lines


@pytest.fixture(scope="module")
def memory_results():
    results: dict[str, dict] = {}
    yield results
    if not results:
        return
    text = "\n".join(["", "=== 显存统计 ==="] + _summary_lines(results))
    print(text, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"memory_footprint_summary_{W4A4_VARIANT}_{RUN_STAMP}.txt").write_text(
        text.lstrip() + "\n", encoding="utf-8"
    )


@pytest.mark.parametrize("name", list(MODELS))
def test_memory_footprint(name, memory_results):
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        pytest.skip("set CUDA_VISIBLE_DEVICES to a single GPU index")
    model_dir = MODELS[name]
    if not (model_dir / "config.json").exists():
        pytest.skip(f"missing artifact directory: {model_dir}")

    result = _run_model(name, model_dir)
    memory_results[name] = result

    assert result["mode"] == name
    assert len(result["answers"]) == 2
    assert all(answer.strip() for answer in result["answers"])
    assert result["after_load_mib"] > result["baseline_mib"]
    assert result["infer_peak_mib"] >= result["after_load_mib"] - 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], Path(sys.argv[3]))
