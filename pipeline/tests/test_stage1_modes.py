import pytest
import torch

from component.calibrate import CalibrationSettings, run_calibration
from component.paths import DEFAULT_CHECKPOINT
from stage1_calibrate import build_parser
from test_artifact_pipeline import GRID, _synthetic_images, _tiny_llava

WEIGHT_KEYS = ("packed_weight", "weight_scale", "out_signs", "out_theta", "weight_spec")


def test_cli_quantize_flags_default_to_w4a4():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.quantize_weight is True
    assert args.quantize_activation is True
    assert parser.parse_args(["--no-quantize-activation"]).quantize_activation is False


def test_quantize_weight_false_is_rejected():
    with pytest.raises(NotImplementedError):
        CalibrationSettings(grid=GRID, quantize_weight=False)


@pytest.fixture(scope="module")
def both_modes(gpu):
    if not DEFAULT_CHECKPOINT.exists():
        pytest.skip(f"processor checkpoint missing: {DEFAULT_CHECKPOINT}")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(DEFAULT_CHECKPOINT)
    outputs = {}
    for quantize_activation in (True, False):
        settings = CalibrationSettings(
            grid=GRID,
            device=gpu,
            calibration_samples=2,
            max_vectors_per_layer=256,
            validation_fraction=0.25,
            seed=0,
            selection="per_layer",
            calibration_batch_size=64,
            dk_sample_size=128,
            quantize_activation=quantize_activation,
            base_checkpoint=str(DEFAULT_CHECKPOINT),
        )
        outputs[settings.mode] = run_calibration(_tiny_llava(gpu), processor, _synthetic_images(), settings)
    return outputs


def test_w4a16_weight_codes_match_w4a4(both_modes):
    w4a4, _ = both_modes["w4a4"]
    w4a16, _ = both_modes["w4a16"]
    assert w4a4["layers"].keys() == w4a16["layers"].keys()
    for name, layer in w4a4["layers"].items():
        other = w4a16["layers"][name]
        assert layer["trials"]["weight"] == other["trials"]["weight"], name
        for key in WEIGHT_KEYS:
            if torch.is_tensor(layer[key]):
                assert torch.equal(layer[key], other[key]), f"{name}.{key}"
            else:
                assert layer[key] == other[key], f"{name}.{key}"


def test_w4a16_artifact_stores_no_activation_state(both_modes):
    w4a16, report = both_modes["w4a16"]
    w4a4, _ = both_modes["w4a4"]
    assert w4a16["quant"]["mode"] == "w4a16"
    assert w4a16["quant"]["quantize_activation"] is False
    assert all(layer["act"] is None for layer in w4a16["layers"].values())
    assert all(layer["trials"]["activation"] is None for layer in w4a16["layers"].values())
    assert all("activation_mse" not in entry for entry in report["layers"].values())
    assert "mean_activation_mse_selected" not in report["summary"]
    assert all(layer["act"] is not None for layer in w4a4["layers"].values())
