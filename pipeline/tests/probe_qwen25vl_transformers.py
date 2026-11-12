"""Probe whether the installed transformers can load and run Qwen2.5-VL-7B-Instruct.

Runs each step in order and stops at the first failure. Results go to stdout and
to runs/dev/qwen/probe_transformers_<version>.log.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch
import transformers
from PIL import Image

MODEL_DIR = Path("/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct")
LOG_DIR = Path(__file__).resolve().parents[1] / "runs" / "dev" / "qwen"


class Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, text: str) -> None:
        self._stdout.write(text)
        self._file.write(text)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()


def step(name: str, fn):
    print(f"\n[STEP] {name}", flush=True)
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001 - probe records any failure
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return None, False
    print(f"[OK]   {name}", flush=True)
    return result, True


def main() -> int:
    dtype_name = sys.argv[1] if len(sys.argv) > 1 else "bfloat16"
    dtype = getattr(torch, dtype_name)
    sys.stdout = Tee(LOG_DIR / f"probe_transformers_{transformers.__version__}_{dtype_name}.log")
    print(f"dtype={dtype_name}", flush=True)
    print(f"transformers={transformers.__version__} torch={torch.__version__} "
          f"cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}", flush=True)
    print(f"model_dir={MODEL_DIR}", flush=True)

    _, ok = step("import Qwen2_5_VLForConditionalGeneration",
                 lambda: __import__("transformers").Qwen2_5_VLForConditionalGeneration)
    if not ok:
        return 1

    from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    _, ok = step("AutoConfig.from_pretrained", lambda: AutoConfig.from_pretrained(MODEL_DIR))
    if not ok:
        return 1

    model, ok = step(
        f"Qwen2_5_VLForConditionalGeneration.from_pretrained ({dtype_name}, cuda)",
        lambda: Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_DIR, torch_dtype=dtype, device_map="cuda"
        ).eval(),
    )
    if not ok:
        return 1

    processor, ok = step("AutoProcessor.from_pretrained", lambda: AutoProcessor.from_pretrained(MODEL_DIR))
    if not ok:
        return 1

    def generate():
        image = Image.new("RGB", (448, 448), color=(200, 60, 60))
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        reply = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        print(f"[REPLY] {reply!r}", flush=True)
        return reply

    reply, ok = step("generate (single image, greedy, 24 tokens)", generate)
    if not ok:
        return 1
    print(f"\nRESULT: SUCCESS, reply={reply!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
