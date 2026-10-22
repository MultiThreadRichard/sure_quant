"""Benchmark the fp16 checkpoint against the W4A16 artifact: answers and decode tokens/s.

Two decode modes run on each model:
  generate  HF model.generate with the default dynamic KV cache.
  graph     static KV cache, every single-token step replayed as one CUDA graph.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

import torch  # noqa: E402

from component.data import load_image_files, make_prompt, model_input_device  # noqa: E402
from component.decode import generate_graphed  # noqa: E402
from component.inference import load_quantized_llava, model_mode  # noqa: E402
from component.paths import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_INFERENCE_IMAGES,
    DEFAULT_INFERENCE_PROMPT,
    RUNS_DIR,
)

DECODE_MODES = ("generate", "graph")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(RUNS_DIR / "llava_w4a16"))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", nargs="+", default=[str(p) for p in DEFAULT_INFERENCE_IMAGES])
    parser.add_argument("--prompt", default="Please describe this image.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--decode", nargs="+", choices=DECODE_MODES, default=list(DECODE_MODES))
    parser.add_argument(
        "--natural-stop",
        action="store_true",
        help="stop at EOS; by default every run decodes exactly max-new-tokens so both models do equal work",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--fuse-shared-inputs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="serve q/k/v and gate/up from one fused W4A16 projection (weight-only artifacts)",
    )
    parser.add_argument(
        "--fuse-norms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run LlamaRMSNorm through the fused CUDA kernel",
    )
    return parser


def load_fp16(checkpoint: str, device: str):
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    model = LlavaForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.float16, device_map={"": device}
    ).eval()
    return model, AutoProcessor.from_pretrained(checkpoint)


@torch.inference_mode()
def generate_new_tokens(model, processor, inputs, args, mode: str) -> torch.Tensor:
    eos = processor.tokenizer.eos_token_id
    if mode == "graph":
        return generate_graphed(
            model,
            inputs,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos,
            suppress_eos=not args.natural_stop,
        )
    gen_kwargs = {"max_new_tokens": args.max_new_tokens, "do_sample": False, "pad_token_id": eos}
    if not args.natural_stop:
        gen_kwargs["min_new_tokens"] = args.max_new_tokens
    generated = model.generate(**inputs, **gen_kwargs)
    return generated[:, inputs["input_ids"].shape[1] :]


@torch.inference_mode()
def benchmark(model, processor, images, args, mode: str) -> dict:
    device = model_input_device(model)
    prompt_text = make_prompt(processor, args.prompt)

    def run_once(image):
        inputs = processor(images=image, text=prompt_text, return_tensors="pt").to(device)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        new_tokens = generate_new_tokens(model, processor, inputs, args, mode)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        text = processor.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0].strip()
        return int(new_tokens.shape[1]), elapsed, text

    run_once(images[0])  # warm-up: first call pays allocator, kernel setup and graph capture costs

    total_tokens, total_seconds = 0, 0.0
    answers: list[str] = []
    for repeat in range(args.repeats):
        for image in images:
            tokens, elapsed, text = run_once(image)
            total_tokens += tokens
            total_seconds += elapsed
            if repeat == 0:
                answers.append(text)
    return {
        "answers": answers,
        "generated_tokens": total_tokens,
        "decode_seconds": total_seconds,
        "tokens_per_second": total_tokens / total_seconds,
    }


def run_variant(name: str | None, loader, images, args) -> list[dict]:
    start = time.perf_counter()
    model, processor = loader()
    load_seconds = time.perf_counter() - start
    if name is None:
        name = model_mode(model)
    results = []
    for mode in args.decode:
        result = benchmark(model, processor, images, args, mode)
        result.update(model=name, mode=mode, load_seconds=load_seconds)
        results.append(result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    args = build_parser().parse_args()
    images = load_image_files(args.images)

    results = run_variant(
        None,
        lambda: load_quantized_llava(
            args.model_dir,
            device=args.device,
            fuse_shared_inputs=args.fuse_shared_inputs,
            fuse_norms=args.fuse_norms,
        ),
        images,
        args,
    ) + run_variant("fp16", lambda: load_fp16(args.checkpoint, args.device), images, args)

    for result in results:
        print(
            f"{result['model']:6s} {result['mode']:8s} load={result['load_seconds']:6.1f}s "
            f"tokens={result['generated_tokens']} decode={result['decode_seconds']:.2f}s "
            f"tok/s={result['tokens_per_second']:.2f}"
        )
    for mode in args.decode:
        quantized = next(r for r in results if r["model"] != "fp16" and r["mode"] == mode)
        fp16 = next(r for r in results if r["model"] == "fp16" and r["mode"] == mode)
        ratio = quantized["tokens_per_second"] / fp16["tokens_per_second"]
        print(f"{quantized['model'].upper()} / FP16 decode speed ratio [{mode}]: {ratio:.3f}")

    for index, path in enumerate(args.images):
        for result in results:
            print(
                f"\n===== {path} [{result['model']} {result['mode']}] =====\n{result['answers'][index]}"
            )


if __name__ == "__main__":
    main()
