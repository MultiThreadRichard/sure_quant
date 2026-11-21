from __future__ import annotations

from pathlib import Path

import pytest
import torch
import transformers

from component.artifact import save_artifact
from component.calibrate import CalibrationSettings
from component.data import load_parquet_images, make_prompt, model_input_device
from component.inference import generate_answers
from component.model_spec import QWEN25VL, resolve_spec
from component.paths import DEFAULT_CALIBRATION_PARQUET
from component.w4a4_calibrate import LAYOUT, load_w4a4_v2, run_calibration_k
from component.w4a4_int_inference import load_w4a4_int_model
from component.w4a4_int_linear import W4A4IntLinear

QWEN_DIR = Path("/home/ecnu01/workspace/models/Qwen2.5-VL-7B-Instruct")
requires_qwen = pytest.mark.skipif(not (QWEN_DIR / "config.json").exists(), reason="Qwen2.5-VL checkpoint missing")

SINGLE_TRIAL = {
    "calibration_steps": [20],
    "calibration_lr": [0.005],
    "clip_ratio": [0.9],
    "lambda_rec": [10.0],
    "lambda_dk": [0.8],
    "lambda_bal": [0.0],
    "lambda_range": [0.01],
}
# The first five selected layers of the vision tower: block 0 attn.qkv, attn.proj, mlp.gate, mlp.up, mlp.down.
LAYER_LIMIT = 5
GATE_NAME = "model.visual.blocks.0.mlp.gate_proj"
DOWN_NAME = "model.visual.blocks.0.mlp.down_proj"


@pytest.fixture(scope="module")
def qwen_w4a4_dir(tmp_path_factory, gpu):
    from transformers import AutoProcessor

    spec = resolve_spec("auto", QWEN_DIR)
    processor = AutoProcessor.from_pretrained(QWEN_DIR)
    model = spec.model_class().from_pretrained(QWEN_DIR, torch_dtype=torch.float16, device_map=gpu)
    spec.pad_model(model)
    images = [
        spec.prepare_image(image)
        for image in load_parquet_images(DEFAULT_CALIBRATION_PARQUET, "image", 2)
    ]
    settings = CalibrationSettings(
        grid=SINGLE_TRIAL,
        device=gpu,
        calibration_samples=2,
        max_vectors_per_layer=256,
        validation_fraction=0.5,
        activation_clip_grid=[0.9],
        arch=spec.arch,
    )
    artifact, report = run_calibration_k(model, processor, images, settings, layer_limit=LAYER_LIMIT)
    out_dir = tmp_path_factory.mktemp("qwen25vl_w4a4_v2")
    save_artifact(out_dir, model_config=model.config, processor=processor, artifact=artifact, report=report)
    del model
    torch.cuda.empty_cache()
    return out_dir


@requires_qwen
def test_artifact_header_and_padded_shapes(qwen_w4a4_dir):
    artifact = load_w4a4_v2(qwen_w4a4_dir)
    assert artifact["arch"] == "qwen25vl"
    assert artifact["image_size"] == 448
    assert artifact["padding"] == QWEN25VL.padding_info()
    assert artifact["transformers_version"] == transformers.__version__
    assert artifact["quant"]["layout"] == LAYOUT
    assert len(artifact["layers"]) == LAYER_LIMIT
    assert artifact["layers"][GATE_NAME]["out_features"] == QWEN25VL.padded_vision_mlp
    assert artifact["layers"][DOWN_NAME]["in_features"] == QWEN25VL.padded_vision_mlp


@pytest.fixture(scope="module")
def qwen_w4a4_model(qwen_w4a4_dir, gpu):
    model, processor = load_w4a4_int_model(qwen_w4a4_dir, device=gpu)
    yield model, processor
    del model
    torch.cuda.empty_cache()


@requires_qwen
def test_padded_gate_rows_produce_exact_zeros(qwen_w4a4_model, gpu):
    model, _ = qwen_w4a4_model
    assert model.config.vision_config.intermediate_size == QWEN25VL.padded_vision_mlp
    gate = model.get_submodule(GATE_NAME)
    assert isinstance(gate, W4A4IntLinear)
    x = torch.randn(1, 16, gate.in_features, device=gpu, dtype=torch.float16)
    y = gate(x)
    assert y.shape[-1] == QWEN25VL.padded_vision_mlp
    assert torch.count_nonzero(y[..., QWEN25VL.real_vision_mlp:]) == 0
    assert torch.isfinite(y).all()


@requires_qwen
def test_w4a4_qwen_forward_and_generate(qwen_w4a4_model):
    model, processor = qwen_w4a4_model
    image = QWEN25VL.prepare_image(load_parquet_images(DEFAULT_CALIBRATION_PARQUET, "image", 1)[0])
    inputs = processor(images=image, text=make_prompt(processor, "Describe this image."), return_tensors="pt")
    device = model_input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    assert torch.isfinite(logits).all()
    answers = generate_answers(model, processor, [image], prompt="Describe this image.", max_new_tokens=8)
    assert len(answers) == 1 and isinstance(answers[0], str)
