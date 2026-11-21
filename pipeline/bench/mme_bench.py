"""MME benchmark for pipeline W4A16/W4A4 artifacts (v1 fake-quant or k128_int4_v2 integer), inference via model.generate only."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from component.artifact import _artifact_path  # noqa: E402
from component.data import model_input_device  # noqa: E402
from component.inference import load_quantized_model  # noqa: E402
from component.paths import HOME, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import LAYOUT as W4A4_INT_LAYOUT  # noqa: E402
from component.w4a4_int_inference import load_w4a4_int_model  # noqa: E402

MME_DATA_DIR = HOME / "workspace" / "data" / "MME" / "data"
MME_DATA_FILES = (
    "test-00000-of-00004-a25dbe3b44c4fda6.parquet",
    "test-00001-of-00004-7d22c7f1aba6fca4.parquet",
    "test-00002-of-00004-594798fd3f5b029c.parquet",
    "test-00003-of-00004-53ae1794f93b1e35.parquet",
)
DEFAULT_MODEL_DIR = RUNS_DIR / "llava_w4a16_v1"
DEFAULT_OUTPUT_DIR = PIPELINE_ROOT / "runs" / "bench" / "mme_v2"


def load_model(model_dir: Path, device: str):
    header = torch.load(_artifact_path(model_dir), map_location="cpu", weights_only=True, mmap=True)
    if header.get("quant", {}).get("layout") == W4A4_INT_LAYOUT:
        return load_w4a4_int_model(model_dir, device=device)
    return load_quantized_model(model_dir, device=device)


def run_mme(
    model,
    processor,
    data_paths: list[Path],
    output_dir: Path,
    *,
    max_new_tokens: int,
    limit: int | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = model_input_device(model)

    for turn, data_path in enumerate(data_paths):
        dataset = load_dataset("parquet", data_files=str(data_path), split="train")
        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))
        print(f">>>>>>>>> load {data_path} ({len(dataset)} samples)", flush=True)

        out_file = output_dir / f"eval_results0{turn}.txt"
        with out_file.open("a", encoding="utf-8") as fout:
            for item in tqdm(dataset, desc=data_path.name):
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": item["question"]},
                    ],
                }]
                text = processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = processor(images=item["image"], text=text, return_tensors="pt").to(device)

                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                new_tokens = generated[:, inputs["input_ids"].shape[1]:]
                response = processor.batch_decode(
                    new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0].strip()

                print(item["category"], item["question_id"], item["question"], item["answer"], response,
                      sep="\t", file=fout)

        print(f">>>>>>>>> end eval {data_path.name} -> {out_file}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--data-dir", default=str(MME_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None, help="samples per parquet file (smoke runs)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data_dir = Path(args.data_dir).expanduser()
    data_paths = [data_dir / name for name in MME_DATA_FILES]
    for path in data_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing MME parquet file: {path}")

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    model_dir = Path(args.model_dir)
    start = time.time()
    model, processor = load_model(model_dir, args.device)
    print(f"Loaded {model_dir} in {time.time() - start:.1f}s", flush=True)

    run_mme(
        model,
        processor,
        data_paths,
        Path(args.output_dir) / model_dir.name,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
    )


if __name__ == "__main__":
    start_time = time.time()
    main()
    print(f">>>>>>>>>>>>> Done, elapsed time: {time.time() - start_time:.2f} seconds")
