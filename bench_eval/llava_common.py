"""Checkpoint metadata and loading shared by the LLaVA benchmark CLIs."""

import argparse
import json
from pathlib import Path

from llava_quant.llava_wa.config import parse_dtype


def derive_quant_label(model_path: str | Path) -> str:
    """Bit-width label (``w4a4`` / ``w4a16``) read from a SureQuant save's config.

    Weights are always packed INT4 in these saves; the activation side is 4-bit
    when the checkpoint quantizes activations and left fp16 otherwise.
    """
    config_path = Path(model_path) / "surequant_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"[warn] could not read {config_path}; labelling the run 'w4a16'")
        return "w4a16"
    num_bits = config.get("surequant", {}).get("num_bits", 4)
    quantize_activation = config.get("model_quantization", {}).get("quantize_activation", False)
    return f"w{num_bits}a{num_bits if quantize_activation else 16}"


def load_models(args: argparse.Namespace):
    """Load the SureQuant save plus (unless skipped) the fp16 baseline."""
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    from llava_quant.llava_wa.persistence import load_quantized_model

    dtype = parse_dtype(args.torch_dtype)
    model_path = Path(args.model_path).expanduser()
    if not (model_path / "surequant_config.json").is_file():
        raise FileNotFoundError(f"Not a SureQuant checkpoint (no surequant_config.json): {model_path}")

    print(f"[load] quantized model from {model_path}")
    quant_model = load_quantized_model(model_path, device_map=args.device_map, torch_dtype=dtype)

    fp16_model = None
    if not args.skip_baseline:
        baseline_path = Path(args.baseline_checkpoint).expanduser()
        print(f"[load] fp16 baseline from {baseline_path}")
        fp16_model = LlavaForConditionalGeneration.from_pretrained(
            baseline_path,
            device_map=args.device_map,
            torch_dtype=dtype,
        ).eval()

    # The two checkpoints share an identical chat template, so a single processor
    # renders byte-identical prompts for both streams.
    processor = AutoProcessor.from_pretrained(model_path)
    return fp16_model, quant_model, processor
