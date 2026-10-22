import copy

import pytest
import torch
from PIL import Image
from torch import nn

from component.artifact import artifact_name, load_artifact, save_artifact
from component.calibrate import CalibrationSettings, run_calibration
from component.data import make_prompt, selected_linear_names
from component.grid import expand_grid, select_per_layer
from component.inference import generate_answers, load_quantized_llava, model_mode
from component.int4 import unpack_signed_int4
from component.paths import DEFAULT_CHECKPOINT, DEFAULT_PROMPT
from component.qlinear import W4A16_MODULES, SharedInputMember
from component.rotation import make_quantizer

GRID = {
    "calibration_steps": [3],
    "calibration_lr": [0.001],
    "clip_ratio": [0.9, 1.0],
    "lambda_rec": [1.0],
    "lambda_dk": [0.8],
    "lambda_bal": [0.0],
    "lambda_range": [0.01],
}
EXPECTED_LAYERS = 28  # 2 vision blocks x 6 + 2 projector + 2 text blocks x 7


def _tiny_llava(device):
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    vision = CLIPVisionConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=336,
        patch_size=14,
        projection_dim=256,
    )
    text = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=32064,
        max_position_embeddings=1024,
    )
    config = LlavaConfig(
        vision_config=vision,
        text_config=text,
        image_token_index=32000,
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
    )
    torch.manual_seed(0)
    return LlavaForConditionalGeneration(config).to(device=device, dtype=torch.float16).eval()


def _synthetic_images():
    return [
        Image.effect_noise((96, 80), 60).convert("RGB"),
        Image.effect_noise((64, 96), 90).convert("RGB"),
    ]


def _set_module(model, name, new):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, new)


class _RepoReferenceLinear(nn.Module):
    """Dequantizes stored codes with the repo rotation inverse, independent of the kernels."""

    def __init__(self, state, bias, device):
        super().__init__()
        in_features, out_features = state["in_features"], state["out_features"]
        self.out_features = out_features

        self.act_q = None
        if state["act"] is not None:
            self.act_q = make_quantizer(in_features, state["act"]["spec"])
            self.act_q.load_state_dict(state["act"]["state_dict"])
            self.act_q.to(device).eval()

        rotation = make_quantizer(out_features, state["weight_spec"]).rotation
        with torch.no_grad():
            rotation.hadamard.signs.copy_(state["out_signs"])
            rotation.givens.theta.copy_(state["out_theta"])
            codes = unpack_signed_int4(state["packed_weight"]).float()
            z = codes * state["weight_scale"].repeat_interleave(128, dim=1)
            w_t = rotation.inverse(z.reshape(in_features, out_features // 128, 128))
        self.register_buffer("weight_t", w_t.reshape(in_features, out_features).to(device))
        self.register_buffer("bias", None if bias is None else bias.float().to(device))

    @torch.no_grad()
    def forward(self, x):
        a = x.reshape(-1, x.shape[-1]).float()
        if self.act_q is not None:
            a = self.act_q(a)["x_hat"]
        y = a @ self.weight_t
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


@pytest.fixture(
    scope="module",
    params=[
        ("per_layer", True),
        ("global", True),
        ("per_layer", False),
        ("global", False),
    ],
    ids=["w4a4-per_layer", "w4a4-global", "w4a16-per_layer", "w4a16-global"],
)
def calibrated(request, gpu, tmp_path_factory):
    if not DEFAULT_CHECKPOINT.exists():
        pytest.skip(f"processor checkpoint missing: {DEFAULT_CHECKPOINT}")
    from transformers import AutoProcessor

    selection, quantize_activation = request.param
    processor = AutoProcessor.from_pretrained(DEFAULT_CHECKPOINT)
    model = _tiny_llava(gpu)
    settings = CalibrationSettings(
        grid=GRID,
        device=gpu,
        calibration_samples=2,
        max_vectors_per_layer=256,
        validation_fraction=0.25,
        seed=0,
        selection=selection,
        calibration_batch_size=64,
        dk_sample_size=128,
        quantize_activation=quantize_activation,
    )
    artifact, report = run_calibration(model, processor, _synthetic_images(), settings)

    out_dir = tmp_path_factory.mktemp(f"{settings.mode}_{selection}") / "model"
    save_artifact(out_dir, model_config=model.config, processor=processor, artifact=artifact, report=report)
    loaded, loaded_processor = load_quantized_llava(out_dir, device=gpu)
    return {
        "model": model,
        "processor": processor,
        "artifact": artifact,
        "report": report,
        "settings": settings,
        "dir": out_dir,
        "loaded": loaded,
        "loaded_processor": loaded_processor,
    }


def test_artifact_covers_every_eligible_linear(calibrated):
    artifact = calibrated["artifact"]
    expected = selected_linear_names(
        calibrated["model"],
        block_size=128,
        quantize_vision=True,
        quantize_mm_proj=True,
        quantize_language=True,
    )
    assert len(expected) == EXPECTED_LAYERS
    assert sorted(artifact["layers"]) == sorted(expected)
    assert not any(f"{name}.weight" in artifact["dense_state"] for name in expected)
    assert (calibrated["dir"] / artifact_name(calibrated["settings"].mode)).exists()
    assert load_artifact(calibrated["dir"])["layers"].keys() == artifact["layers"].keys()


def test_report_choices_follow_selection_rule(calibrated):
    report = calibrated["report"]
    settings = calibrated["settings"]
    trials = expand_grid(GRID)
    layers = report["layers"]
    assert all(len(entry["weight_mse"]) == len(trials) for entry in layers.values())
    assert report["mode"] == settings.mode
    assert ("activation_mse" in next(iter(layers.values()))) == settings.quantize_activation

    if settings.selection == "global":
        assert report["global_trial"] in {t.label for t in trials}
        assert set(report["summary"]["weight_choice_histogram"]) == {report["global_trial"]}
    else:
        for name, entry in layers.items():
            best_weight = trials[select_per_layer(entry["weight_mse"])].label
            assert entry["weight_trial"] == best_weight, name
    if settings.quantize_activation:
        for name, entry in layers.items():
            assert len(entry["activation_trials"]) == len(entry["activation_mse"]), name
            assert len(entry["activation_mse"]) >= len(trials), name
            best_act = entry["activation_trials"][select_per_layer(entry["activation_mse"])]
            assert entry["activation_trial"] == best_act, name


def test_loaded_model_replaces_only_eligible_linears(calibrated):
    loaded = calibrated["loaded"]
    replaced = {name for name, module in loaded.named_modules() if isinstance(module, W4A16_MODULES)}
    assert replaced == set(calibrated["artifact"]["layers"])
    assert len(replaced) == EXPECTED_LAYERS
    expected_mode = "w4a4" if calibrated["settings"].quantize_activation else "w4a16"
    assert model_mode(loaded) == expected_mode
    assert type(loaded.get_output_embeddings()) is nn.Linear
    assert not any("lm_head" in name for name in replaced)


@pytest.fixture(scope="module")
def reference_pair(calibrated, gpu):
    """Repo-math reference model plus the input each eligible linear sees in one forward pass."""
    reference = copy.deepcopy(calibrated["model"])
    for name, state in calibrated["artifact"]["layers"].items():
        original = reference.get_submodule(name)
        bias = original.bias.detach() if original.bias is not None else None
        _set_module(reference, name, _RepoReferenceLinear(state, bias, gpu))

    processor = calibrated["loaded_processor"]
    inputs = processor(
        images=_synthetic_images()[0],
        text=make_prompt(processor, DEFAULT_PROMPT),
        return_tensors="pt",
    ).to(gpu)
    captured = {}

    def capture(name):
        def hook(_module, args):
            captured[name] = args[0].detach().clone()

        return hook

    handles = [reference.get_submodule(n).register_forward_pre_hook(capture(n)) for n in calibrated["artifact"]["layers"]]
    with torch.inference_mode():
        expected = reference(**inputs).logits.float()
    for handle in handles:
        handle.remove()
    return {"reference": reference, "inputs": inputs, "expected": expected, "captured": captured}


def test_w4a16_linears_match_reference_on_real_activations(calibrated, reference_pair):
    loaded = calibrated["loaded"]
    worst = 0.0
    with torch.inference_mode():
        for name in calibrated["artifact"]["layers"]:
            x = reference_pair["captured"][name]
            got = loaded.get_submodule(name)(x).float()
            expected = reference_pair["reference"].get_submodule(name)(x).float()
            worst = max(worst, float((got - expected).norm() / expected.norm()))
    assert worst < 2e-3, worst


def test_shared_input_fusion_matches_separate_projections(calibrated, gpu):
    members = [m for m in calibrated["loaded"].modules() if isinstance(m, SharedInputMember)]
    if calibrated["settings"].quantize_activation:
        assert not members
        pytest.skip("activation-quantized layers are never fused")
    # q/k/v in each of the 2 vision and 2 text blocks, plus gate/up in each of the 2 text blocks
    assert len(members) == 2 * 3 + 2 * 3 + 2 * 2
    unfused, _ = load_quantized_llava(calibrated["dir"], device=gpu, fuse_shared_inputs=False)
    inputs = calibrated["loaded_processor"](
        images=_synthetic_images()[0], text=make_prompt(calibrated["loaded_processor"], DEFAULT_PROMPT), return_tensors="pt"
    ).to(gpu)
    with torch.inference_mode():
        fused_logits = calibrated["loaded"](**inputs).logits.float()
        plain_logits = unfused(**inputs).logits.float()
    relative = float((fused_logits - plain_logits).norm() / plain_logits.norm())
    assert relative < 1e-3, relative


def test_w4a16_logits_within_fp16_sensitivity(calibrated, reference_pair):
    # 4-bit activations amplify fp16 rounding: the fp16 reference alone differs from an
    # fp32 run by ~0.15 relative in logits on this model, so the end-to-end bound is loose.
    with torch.inference_mode():
        got = calibrated["loaded"](**reference_pair["inputs"]).logits.float()
    expected = reference_pair["expected"]
    assert got.shape == expected.shape
    relative = float((got - expected).norm() / expected.norm())
    assert relative < 0.25, relative


def test_generate_answers_through_w4a16_model(calibrated):
    answers = generate_answers(
        calibrated["loaded"],
        calibrated["loaded_processor"],
        _synthetic_images(),
        prompt=DEFAULT_PROMPT,
        max_new_tokens=4,
    )
    assert len(answers) == 2
    assert all(isinstance(answer, str) for answer in answers)
