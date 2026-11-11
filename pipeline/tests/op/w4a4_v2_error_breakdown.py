"""Split the W4A4 v2 layer-output error into activation and weight parts, and estimate block GPTQ rounding.

Analysis only: nothing here writes an artifact. Each layer is searched with the default grid on a uniform
1024-vector calibration sample, then scored on held-out eval images. Rounding variants share the same
rotation, activation clip, and per-block weight scales; only the weight codes differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
for path in (PIPELINE_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from transformers import AutoProcessor, LlavaForConditionalGeneration  # noqa: E402

from calib_probe_w4a4_v2 import DEFAULT_EVAL_PARQUET, DEFAULT_GRID, LAYERS, collect_per_image, uniform_sample  # noqa: E402
from component import w4a4_int_ref as ref  # noqa: E402
from component.calibrate import ACTIVATION_CLIP_GRID, CalibrationSettings  # noqa: E402
from component.data import load_parquet_images, make_prompt, split_train_validation  # noqa: E402
from component.grid import expand_grid  # noqa: E402
from component.paths import DEFAULT_CALIBRATION_PARQUET, DEFAULT_CHECKPOINT, DEFAULT_PROMPT, RUNS_DIR  # noqa: E402
from component.w4a4_calibrate import WEIGHT_CLIP_GRID, search_layer  # noqa: E402

BLK = ref.BLK


def rel_mse(y: torch.Tensor, y_ref: torch.Tensor, energy: float) -> float:
    return float((y - y_ref).square().mean()) / energy


def block_hessian(x_all: list[torch.Tensor], signs, theta, nb: int, device) -> torch.Tensor:
    """Per-block second moment of the rotated calibration activations, E[z_b z_b^T], shape [nb, 128, 128]."""
    H = torch.zeros(nb, BLK, BLK, device=device)
    count = 0
    for chunk in torch.split(torch.cat(x_all, 0), 8192):
        z = ref.rotate(chunk.to(device).float(), signs, theta)
        H += torch.einsum("rbi,rbj->bij", z, z)
        count += len(chunk)
    return H / count


def gptq_blocks(z3: torch.Tensor, scale: torch.Tensor, H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Round rotated weights [N, nb, 128] to the fixed per-block scale, compensating error inside each block."""
    out = torch.empty_like(z3)
    eye = torch.eye(BLK, device=z3.device)
    for b in range(z3.shape[1]):
        h = H[b] + damp * H[b].diagonal().mean() * eye
        hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
        u = torch.linalg.cholesky(hinv, upper=True)
        work = z3[:, b].clone()
        s = scale[:, b]
        for j in range(BLK):
            wj = work[:, j]
            qj = torch.clamp(torch.round(wj / s), ref.QMIN, ref.QMAX) * s
            out[:, b, j] = qj
            err = (wj - qj) / u[j, j]
            work[:, j + 1:] -= err[:, None] * u[j, j + 1:][None, :]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--calib-parquet", default=str(DEFAULT_CALIBRATION_PARQUET))
    parser.add_argument("--eval-parquet", default=str(DEFAULT_EVAL_PARQUET))
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--eval-vectors", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=str(RUNS_DIR / "dev"))
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = LlavaForConditionalGeneration.from_pretrained(
        args.checkpoint, torch_dtype=torch.float16, device_map=args.device
    ).eval()
    prompt = make_prompt(processor, DEFAULT_PROMPT)
    calib_images = load_parquet_images(args.calib_parquet, "image", args.calibration_samples)
    eval_images = load_parquet_images(args.eval_parquet, "image", args.eval_samples)
    calib = collect_per_image(model, processor, calib_images, prompt, LAYERS)
    evald = collect_per_image(model, processor, eval_images, prompt, LAYERS)

    rows = []
    for layer_index, name in enumerate(LAYERS):
        start = time.time()
        linear = model.get_submodule(name)
        w = linear.weight.detach().float().to(args.device)
        N, K = w.shape
        nb = K // BLK

        values, _ = uniform_sample(calib[name], 1024, args.seed + layer_index)
        act_train, act_val = split_train_validation(values, 0.2, args.seed + layer_index)
        settings = CalibrationSettings(
            grid=DEFAULT_GRID, device=args.device, max_vectors_per_layer=1024, seed=args.seed,
            prompt=DEFAULT_PROMPT, activation_clip_grid=list(ACTIVATION_CLIP_GRID),
        )
        choice = search_layer(layer_index, linear.weight, act_train, act_val,
                              expand_grid(settings.grid), settings, WEIGHT_CLIP_GRID)
        fit = choice.fit
        signs, theta = fit.signs, fit.theta
        act_clip, weight_clip = fit.trial.clip_ratio, choice.weight_clip

        with torch.no_grad():
            eval_x = torch.cat([b.float() for b in evald[name]], 0)
            g = torch.Generator().manual_seed(args.seed)
            eval_x = eval_x[torch.randperm(len(eval_x), generator=g)[: args.eval_vectors]].to(args.device)
            y_ref = eval_x @ w.T
            energy = float(y_ref.square().mean())

            zx = ref.rotate(eval_x, signs, theta).reshape(len(eval_x), K)
            qa, sa = ref.quantize_activation(zx.reshape(len(eval_x), nb, BLK), act_clip)
            zx_hat = (qa.float() * sa[..., None]).reshape(len(eval_x), K)

            qw, sw = ref.quantize_weight(w, signs, theta, clip=weight_clip)
            zw = ref.rotate(w, signs, theta).reshape(N, K)
            zw_rtn = (qw.float().reshape(N, nb, BLK) * sw.float()[..., None]).reshape(N, K)

            H = block_hessian(calib[name], signs, theta, nb, args.device)
            zw_gptq = gptq_blocks(zw.reshape(N, nb, BLK), sw.float(), H).reshape(N, K)

            row = {
                "layer": name, "act_clip": act_clip, "weight_clip": weight_clip,
                "search_val_rel_mse": choice.output_rel_mse,
                "full_rtn": rel_mse(zx_hat @ zw_rtn.T, y_ref, energy),
                "weight_only_rtn": rel_mse(zx @ zw_rtn.T, y_ref, energy),
                "act_only_rtn": rel_mse(zx_hat @ zw.T, y_ref, energy),
                "full_gptq": rel_mse(zx_hat @ zw_gptq.T, y_ref, energy),
                "weight_only_gptq": rel_mse(zx @ zw_gptq.T, y_ref, energy),
                "seconds": round(time.time() - start, 1),
            }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del H, zw_gptq, zw_rtn, zw, zx, zx_hat, y_ref
        torch.cuda.empty_cache()

    out = out_dir / f"w4a4_v2_error_breakdown_{stamp}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
