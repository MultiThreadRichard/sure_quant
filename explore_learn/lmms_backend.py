"""lmms-eval backend for the Qwen2.5-VL-7B B_all / P_all variants: FP16 model + W4A4 fake quantisation of rot.pt.

Only __init__ differs from the base wrapper (qwen_vl_base.Qwen2_5_VL): the FP16 model is loaded unpadded
(common.load_model_fp16), the 358 fake-quant hooks are installed (fakequant.apply_fake_quant), and images are resized
to 448x448 bicubic before the base class encodes them, as in the calibration data.
Registered as qwen_bc_fakeq by run_lmms.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lmms_eval.api.model import lmms  # noqa: E402

from common import IMG_SIZE, load_model_fp16  # noqa: E402
from fakequant import EXPECTED_LINEARS, apply_fake_quant  # noqa: E402
from qwen_vl_base import Qwen2_5_VL as QwenBase  # noqa: E402


class FakeQuantQwen(QwenBase):
    def __init__(self, rot: str, device: str = "cuda:1", batch_size: int = 1, use_cache: bool = True,
                 scope: str = "all"):
        if scope != "all":
            raise ValueError(f"only scope='all' ({EXPECTED_LINEARS} linears) is supported, got {scope!r}")
        lmms.__init__(self)
        self.accelerator = Accelerator()
        self._device = torch.device(device)
        self.device_map = device
        model, processor = load_model_fp16(device)
        n = apply_fake_quant(model, Path(rot), device)
        if n != EXPECTED_LINEARS:
            raise RuntimeError(f"expected {EXPECTED_LINEARS} quantised linears, applied {n}")
        self._model = model
        self.processor = processor
        self._tokenizer = processor.tokenizer
        self._config = model.config
        self._max_length = 2048
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self._rank = 0
        self._world_size = 1
        self.min_pixels = 256 * 28 * 28
        self.max_pixels = 1605632
        self.eval_image_size = None
        self.image_min_pixels = self.min_pixels
        self.image_max_pixels = self.max_pixels
        self.video_min_pixels = self.min_pixels
        self.video_max_pixels = self.max_pixels
        self.max_num_frames = 32
        self.fps = None
        self.video_nframes = None
        self.system_prompt = "You are a helpful assistant."
        self.reasoning_prompt = None
        self.interleave_visuals = False

    def _encode_image_data_url(self, image: Image.Image) -> str:
        image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        return super()._encode_image_data_url(image)
