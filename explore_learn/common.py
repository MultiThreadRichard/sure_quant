"""Shared constants, calibration/held-out data, and FP16 model loading for the Qwen2.5-VL-7B B_all / P_all variants.

Only data and model locations are external (absolute paths); no code is imported from outside this directory.
The model is loaded unpadded: vision MLP down_proj inputs (3420) are zero-padded inside calibrate.py only for
calibration, and the padding is recorded in rot.pt ("pad": 3456), see fakequant.py.
"""

from __future__ import annotations

import io
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

MODEL_DIR = "/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct"
FLICKR_DIR = Path("/home/ecnu01/workspace/data/flickr30k/data")
PROMPT = "Please describe this image."
IMG_SIZE = 448  # fixed 448x448 input for calibration and evaluation

# (parquet file, first row, end row). Calibration: rows 0-127. Held-out (logging only): rows 128-227.
CALIB_SPLIT = ("test-00000-of-00009.parquet", 0, 128)
VAL_SPLIT = ("test-00000-of-00009.parquet", 128, 228)


def load_images(split, *, flickr_dir=None):
    """Yield (row_index, RGB PIL image resized to 448x448 bicubic, list of captions) from a flickr30k split."""
    fname, lo, hi = split
    parquet = pq.ParquetFile(Path(flickr_dir or FLICKR_DIR) / fname)
    if not 0 <= lo < hi <= parquet.metadata.num_rows:
        raise ValueError(f"Invalid Flickr30k split {split}")
    from itertools import islice
    batches = parquet.iter_batches(batch_size=16, columns=["image", "caption"])
    rows = (row for batch in batches for row in batch.to_pylist())
    for offset, row in enumerate(islice(rows, lo, hi)):
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        yield lo + offset, img, row["caption"]


def build_inputs(processor, image, caption: str | None, device: str):
    """Chat-formatted inputs. With a caption: (inputs for prompt + caption, prompt_len). Without: inputs only."""
    user = [{"type": "image"}, {"type": "text", "text": PROMPT}]
    prompt_text = processor.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                                add_generation_prompt=True)
    if caption is None:
        return processor(text=[prompt_text], images=[image], return_tensors="pt").to(device)
    full_text = processor.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": [{"type": "text", "text": caption}]}],
        tokenize=False,
    )
    inputs = processor(text=[full_text], images=[image], return_tensors="pt").to(device)
    prompt_len = processor(text=[prompt_text], images=[image], return_tensors="pt").input_ids.shape[1]
    return inputs, prompt_len


def load_model_fp16(device: str, *, model_dir=None, local_files_only=False):
    """Qwen2.5-VL-7B-Instruct in FP16, eval mode, no grads, vision MLP NOT padded (FP16 reference structure)."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model_dir = model_dir or MODEL_DIR
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=local_files_only, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=local_files_only)
    return model, processor
