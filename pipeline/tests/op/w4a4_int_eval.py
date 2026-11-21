"""Held-out check of a LLaVA variant against the fp16 checkpoint: greedy answers and first-token logits.

Run once per variant (fp16, the integer W4A4 artifact, or the v1 fake-quant W4A4 artifact). Each run saves its
answers and first-step logits to runs/dev; with --reference, the run also compares against that file.
Images come from a parquet shard that the calibration did not use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402

from component.data import load_parquet_images, make_prompt, model_input_device  # noqa: E402
from component.paths import DEFAULT_CHECKPOINT, DEFAULT_PROMPT, RUNS_DIR  # noqa: E402

DEFAULT_EVAL_PARQUET = Path.home() / "workspace" / "data" / "flickr30k" / "data" / "test-00001-of-00009.parquet"


def load_variant(variant: str, model_dir: str, device: str):
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    if variant == "fp16":
        processor = AutoProcessor.from_pretrained(model_dir)
        model = LlavaForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.float16, device_map=device
        ).eval()
        return model, processor
    if variant == "w4a4_int":
        from component.w4a4_int_inference import load_w4a4_int_model

        return load_w4a4_int_model(model_dir, device=device)
    if variant == "v1_fakequant":
        from component.inference import load_quantized_model

        return load_quantized_model(model_dir, device=device)
    raise ValueError(variant)


@torch.inference_mode()
def run(model, processor, images, prompt: str, max_new_tokens: int):
    device = model_input_device(model)
    prompt_text = make_prompt(processor, prompt)
    answers, first_logits = [], []
    for image in images:
        inputs = processor(images=image, text=prompt_text, return_tensors="pt").to(device)
        logits = model(**inputs).logits[0, -1].float().cpu()
        first_logits.append(logits)
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        answers.append(processor.batch_decode(new_tokens, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=True)[0].strip())
    return answers, torch.stack(first_logits)


def compare(answers, logits, ref_answers, ref_logits) -> dict:
    top1 = (logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(logits, ref_logits, dim=-1).mean().item()
    exact = sum(a == b for a, b in zip(answers, ref_answers)) / len(answers)
    prefix = []
    for a, b in zip(answers, ref_answers):
        n = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                break
            n += 1
        prefix.append(n / max(len(a), len(b), 1))
    return {
        "first_token_top1_agreement": top1,
        "first_logits_cosine_mean": cos,
        "answer_exact_match": exact,
        "answer_common_prefix_ratio_mean": sum(prefix) / len(prefix),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("fp16", "w4a4_int", "v1_fakequant"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--parquet", default=str(DEFAULT_EVAL_PARQUET))
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference", default=None, help="saved fp16 result (.pt) to compare against")
    parser.add_argument("--out-dir", default=str(RUNS_DIR / "dev" / "w4a4_v2" / "eval"))
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = load_parquet_images(args.parquet, args.image_column, args.count)

    start = time.time()
    model, processor = load_variant(args.variant, args.model_dir, args.device)
    answers, logits = run(model, processor, images, args.prompt, args.max_new_tokens)
    print(f"{args.variant}: {len(images)} images in {time.time() - start:.1f}s", flush=True)

    saved = out_dir / f"w4a4_int_eval_{args.variant}_{stamp}.pt"
    torch.save({"answers": answers, "first_logits": logits, "parquet": args.parquet}, saved)
    result = {"variant": args.variant, "model_dir": args.model_dir, "count": len(images),
              "parquet": args.parquet, "answers_head": answers[:3]}
    if args.reference:
        ref = torch.load(args.reference, weights_only=False)
        result["reference"] = args.reference
        result.update(compare(answers, logits, ref["answers"], ref["first_logits"]))
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    (out_dir / f"w4a4_int_eval_{args.variant}_{stamp}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
