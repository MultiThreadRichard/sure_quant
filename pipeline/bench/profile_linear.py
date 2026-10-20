"""Per-step timing of one W4A16Linear at decode (M=1) and prefill (M=~600) shapes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from component.calibrate import CalibrationSettings, LayerSearch, _export_layer  # noqa: E402
from component.cuda_ext import act_rotate_quant, inverse_rotate, w4a16_matmul  # noqa: E402
from component.grid import Trial  # noqa: E402
from component.qlinear import W4A16Linear  # noqa: E402
from component.rotation import make_quantizer  # noqa: E402

SPEC = {"block_size": 128, "num_bits": 4, "clip_ratio": 0.9, "scale_granularity": "per_vector_block",
        "order": "hadamard_givens", "rotation_strategy": "rotation"}


def make_layer(in_f, out_f, device):
    torch.manual_seed(0)
    weight = torch.randn(out_f, in_f) * 0.02
    act_q = make_quantizer(in_f, SPEC)
    weight_q = make_quantizer(out_f, SPEC)
    with torch.no_grad():
        act_q.rotation.givens.theta.normal_(0, 0.5)
        weight_q.rotation.givens.theta.normal_(0, 0.5)
    trial = Trial(0, 1, 1e-3, 0.9, 1.0, 0.8, 0.0, 0.01)
    search = LayerSearch(name="x", in_features=in_f, out_features=out_f)
    settings = CalibrationSettings(grid={}, device=device)
    state = _export_layer(search, weight, settings, trial, act_q.state_dict(), trial, weight_q.state_dict())
    return W4A16Linear(state, None, device=device)


def timed(fn, iters=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters  # microseconds


@torch.no_grad()
def main():
    device = "cuda:0"
    print(f"device {torch.cuda.get_device_name(0)}")
    for in_f, out_f in [(4096, 4096), (4096, 11008), (11008, 4096)]:
        layer = make_layer(in_f, out_f, device)
        x1 = torch.randn(1, in_f, device=device, dtype=torch.float16)
        x600 = torch.randn(600, in_f, device=device, dtype=torch.float16)
        print(f"\nlayer in={in_f} out={out_f}")
        for label, x in [("M=1", x1), ("M=600", x600)]:
            a = act_rotate_quant(x, layer.act_signs, layer.act_ang, layer.act_clip, layer.act_qmax)
            z = w4a16_matmul(a, layer.packed_weight, layer.weight_scale)
            t_act = timed(lambda: act_rotate_quant(x, layer.act_signs, layer.act_ang, layer.act_clip, layer.act_qmax))
            t_mm = timed(lambda: w4a16_matmul(a, layer.packed_weight, layer.weight_scale))
            t_inv = timed(lambda: inverse_rotate(z, layer.out_signs, layer.out_theta))
            t_full = timed(lambda: layer(x))
            print(f"  {label}: act_quant={t_act:8.1f}us matmul={t_mm:7.1f}us inv_rot={t_inv:7.1f}us full={t_full:8.1f}us")
        w_fp = torch.randn(out_f, in_f, device=device, dtype=torch.float16)
        t_fp = timed(lambda: torch.nn.functional.linear(x1, w_fp))
        print(f"  fp16 nn.Linear M=1: {t_fp:7.1f}us")


if __name__ == "__main__":
    main()
