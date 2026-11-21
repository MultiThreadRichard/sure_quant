"""Experiment: store the w4a4_v2 activation block scale as fp16 instead of fp32.

The fp16 variant is generated from cuda_op/opt2/w4a4_int_sm120.cu by replacing only the scale dtype
(plus the fp16 round trip the scale needs before quantisation). Each replacement is counted, so the
variant differs from production in those places only. The production kernel is not modified.

Precision: real activations from the llava_w4a4_v2_asym_02 forward; error against an fp64 reference.
Speed and memory: CUDA-event timing of act-quant + matmul, and the bytes held by the scale tensor.
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component import w4a4_int_ops as ops  # noqa: E402
from component import w4a4_int_ref as ref  # noqa: E402
from component.cuda_ext import _load  # noqa: E402
from component.data import load_image_files, make_prompt  # noqa: E402
from component.paths import BUILD_DIR, DEFAULT_INFERENCE_IMAGES, DEFAULT_PROMPT, REPO_ROOT, RUNS_DIR  # noqa: E402
from component.w4a4_int_inference import load_w4a4_int_model  # noqa: E402
from component.w4a4_int_linear import W4A4IntLinear  # noqa: E402

MODEL_DIR = RUNS_DIR / "llava_w4a4_v2_asym_02"
EVAL_DIR = RUNS_DIR / "dev" / "w4a4_v2" / "eval"
PROBE_DIR = RUNS_DIR / "dev" / "w4a4_v2" / "probe"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
VARIANT = "w4a4_int_sm120_fp16s"
HALF_MIN_NORMAL = 6.103515625e-05

# (old, new, expected occurrences in the production source)
REPLACEMENTS = [
    ("constexpr float QUANT_EPS = 1e-8f;",
     "constexpr float HALF_SCALE_MIN = 6.103515625e-05f;\nconstexpr float HALF_SCALE_MAX = 65504.0f;", 1),
    ("float* __restrict__ s_out, int16_t* __restrict__ ws_out",
     "__half* __restrict__ s_out, int16_t* __restrict__ ws_out", 1),
    ("    const float scale = fmaxf(amax * clip / (float)qmax, QUANT_EPS);",
     "    const __half scale_h = __float2half_rn(fminf(fmaxf(amax * clip / (float)qmax, HALF_SCALE_MIN), HALF_SCALE_MAX));\n"
     "    const float scale = __half2float(scale_h);", 1),
    ("if (lane == 0) s_out[(size_t)m * nb + b] = scale;",
     "if (lane == 0) s_out[(size_t)m * nb + b] = scale_h;", 1),
    ("const float* __restrict__ s,", "const __half* __restrict__ s,", 2),
    ("float* ss = reinterpret_cast<float*>(smem + (size_t)M * K);",
     "__half* ss = reinterpret_cast<__half*>(smem + (size_t)M * K);", 1),
    ("acc[m] += (float)(dot - corr * wsum) * ss[m * nb + kb] * sw[u];",
     "acc[m] += (float)(dot - corr * wsum) * __half2float(ss[m * nb + kb]) * sw[u];", 1),
    ("rs = s[(size_t)row * nb + kb];", "rs = __half2float(s[(size_t)row * nb + kb]);", 1),
    ("const int8_t* q, const float* s,", "const int8_t* q, const __half* s,", 2),
    ("const int64_t smem = M * K + M * nb * (int64_t)sizeof(float);",
     "const int64_t smem = M * K + M * nb * (int64_t)sizeof(__half);", 1),
    ("s.scalar_type() == at::kFloat && s.is_contiguous()", "s.scalar_type() == at::kHalf && s.is_contiguous()", 2),
    ('"s must be contiguous fp32 [M,K/128]"', '"s must be contiguous fp16 [M,K/128]"', 2),
    ("auto s = torch::empty({M, nb}, x.options().dtype(at::kFloat));",
     "auto s = torch::empty({M, nb}, x.options().dtype(at::kHalf));", 1),
    ("s.data_ptr<float>(), ws.data_ptr<int16_t>(), (int)K,",
     "reinterpret_cast<__half*>(s.data_ptr<at::Half>()), ws.data_ptr<int16_t>(), (int)K,", 1),
    ("(q.data_ptr<int8_t>(), s.data_ptr<float>()",
     "(q.data_ptr<int8_t>(), reinterpret_cast<const __half*>(s.data_ptr<at::Half>())", 4),
    ("[M,K/128] fp32", "[M,K/128] fp16", 2),
    ("fp32 block scales S", "fp16 block scales S", 1),
]


def _variant_source() -> Path:
    text = (REPO_ROOT / "cuda_op" / "opt2" / "w4a4_int_sm120.cu").read_text()
    for old, new, count in REPLACEMENTS:
        found = text.count(old)
        assert found == count, f"expected {count} occurrences of {old!r}, found {found}"
        text = text.replace(old, new)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    path = BUILD_DIR / f"{VARIANT}.cu"
    path.write_text(text)
    return path


@pytest.fixture(scope="module")
def ext16(gpu):
    return _load(VARIANT, _variant_source())


@pytest.fixture(scope="module")
def layers(gpu):
    model, processor = load_w4a4_int_model(MODEL_DIR, device=gpu)
    names = [n for n, m in model.named_modules() if isinstance(m, W4A4IntLinear)]

    def first(pred):
        return next(n for n in names if pred(n))

    chosen = [
        first(lambda n: "language" in n and n.endswith("down_proj")),
        first(lambda n: "language" in n and n.endswith("q_proj")),
        first(lambda n: "vision" in n and n.endswith("fc1")),
    ]
    print("chosen layers:", chosen)
    captured: dict[str, torch.Tensor] = {}
    handles = [
        model.get_submodule(n).register_forward_hook(
            lambda _m, inp, _o, n=n: captured.__setitem__(n, inp[0].detach().reshape(-1, inp[0].shape[-1]).clone())
        )
        for n in chosen
    ]
    image = load_image_files([str(DEFAULT_INFERENCE_IMAGES[0])])[0]
    inputs = processor(images=image, text=make_prompt(processor, DEFAULT_PROMPT), return_tensors="pt").to(gpu)
    with torch.inference_mode():
        model(**inputs)
    for h in handles:
        h.remove()

    out = {}
    for n in chosen:
        m = model.get_submodule(n)
        out[n] = {
            "x": captured[n],
            "signs": m.act_signs.clone(),
            "ang": m.act_ang.clone(),
            "clip": float(m.act_clip),
            "packed": m.packed_weight.clone(),
            "wscale": m.weight_scale.clone(),
            "wzero": None if m.weight_zero is None else m.weight_zero.clone(),
        }
    del model, handles
    torch.cuda.empty_cache()
    return out


def _cases(x: torch.Tensor):
    return (("prefill", x), ("decode", x[-1:].contiguous()))


def _matmul(ext, q, s, ws, packed, wscale, wzero):
    if q.shape[0] <= ops.GEMV_MAX_ROWS:
        return ext.w4a4_gemv_stream_sm120(q, s, packed, wscale, wzero)
    return ext.w4a4_gemm_tc_sm120(q, s, ws, packed, wscale, wzero)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def test_fp16_scale_precision(layers, ext16, gpu):
    rows = []
    for name, L in layers.items():
        qw = ref.unpack_offset_int4(L["packed"])
        for case, x in _cases(L["x"]):
            q32, s32, ws32 = ops.act_quant_int4(x, L["signs"], L["ang"], clip=L["clip"], qmax=7)
            q16, s16, ws16 = ext16.act_quant_int4_sm120(x, L["signs"], L["ang"], L["clip"], 7)
            assert s16.dtype == torch.float16
            assert torch.equal(ws16.int(), ref.window_sums(q16))

            y32 = ops.w4a4_matmul(q32, s32, ws32, L["packed"], L["wscale"], L["wzero"])
            y16 = _matmul(ext16, q16, s16, ws16, L["packed"], L["wscale"], L["wzero"])
            assert torch.isfinite(y16).all() and torch.isfinite(s16.float()).all()

            exact32 = ref.reference_gemm(q32, s32, qw, L["wscale"], L["wzero"])
            exact16 = ref.reference_gemm(q16, s16.float(), qw, L["wscale"], L["wzero"])
            rel32 = _rel(y32, exact32)
            rel16 = _rel(y16, exact16)
            row = {
                "layer": name,
                "case": case,
                "M": int(x.shape[0]),
                "K": int(x.shape[1]),
                "N": int(L["packed"].shape[0]),
                "rel_err_fp32_scale": rel32,
                "rel_err_fp16_scale": rel16,
                "rel_diff_fp16_vs_fp32_output": _rel(y16.float(), y32.float()),
                "cosine_fp16_vs_fp32_output": float(
                    F.cosine_similarity(y16.float().flatten(), y32.float().flatten(), dim=0)
                ),
                "code_mismatch_fraction": float((q16.int() != q32.int()).float().mean()),
                "max_scale_rel_diff": float(((s16.float() - s32) / s32).abs().max()),
                "blocks": int(s32.numel()),
                "blocks_below_fp16_min_normal": int((s32 < HALF_MIN_NORMAL).sum()),
                "max_abs_scale": float(s32.max()),
            }
            rows.append(row)
            assert rel16 <= 1.05 * rel32 + 1e-4, row

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"scale_fp16_precision_{STAMP}.json"
    out.write_text(json.dumps({"gpu": gpu, "rows": rows}, indent=2))
    for r in rows:
        print(
            f"[{r['layer']} {r['case']} M={r['M']} K={r['K']} N={r['N']}] "
            f"rel32 {r['rel_err_fp32_scale']:.6f} rel16 {r['rel_err_fp16_scale']:.6f} "
            f"diff {r['rel_diff_fp16_vs_fp32_output']:.2e} cos {r['cosine_fp16_vs_fp32_output']:.7f} "
            f"code_mismatch {r['code_mismatch_fraction']:.2e} small_blocks {r['blocks_below_fp16_min_normal']}"
        )
    print(f"precision json: {out}")


def _time_us(fn, warmup: int = 10, iters: int = 50, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    per_call = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        per_call.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(per_call)


def test_fp16_scale_timing_and_memory(layers, ext16, gpu):
    ext32 = _load("w4a4_int_sm120", ops.W4A4_INT_CUDA_SOURCE)
    rows = []
    for name, L in layers.items():
        for case, x in _cases(L["x"]):
            def run32():
                q, s, ws = ext32.act_quant_int4_sm120(x, L["signs"], L["ang"], L["clip"], 7)
                return _matmul(ext32, q, s, ws, L["packed"], L["wscale"], L["wzero"])

            def run16():
                q, s, ws = ext16.act_quant_int4_sm120(x, L["signs"], L["ang"], L["clip"], 7)
                return _matmul(ext16, q, s, ws, L["packed"], L["wscale"], L["wzero"])

            _, s32, _ = ops.act_quant_int4(x, L["signs"], L["ang"], clip=L["clip"], qmax=7)
            _, s16, _ = ext16.act_quant_int4_sm120(x, L["signs"], L["ang"], L["clip"], 7)
            t32 = _time_us(run32)
            t16 = _time_us(run16)
            rows.append(
                {
                    "layer": name,
                    "case": case,
                    "M": int(x.shape[0]),
                    "K": int(x.shape[1]),
                    "N": int(L["packed"].shape[0]),
                    "act_quant_plus_matmul_us_fp32_scale": t32,
                    "act_quant_plus_matmul_us_fp16_scale": t16,
                    "scale_bytes_fp32": s32.numel() * s32.element_size(),
                    "scale_bytes_fp16": s16.numel() * s16.element_size(),
                }
            )

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    out = PROBE_DIR / f"scale_fp16_timing_{STAMP}.json"
    out.write_text(json.dumps({"gpu": gpu, "warmup": 10, "iters": 50, "rows": rows}, indent=2))
    for r in rows:
        print(
            f"[{r['layer']} {r['case']} M={r['M']} K={r['K']} N={r['N']}] "
            f"fp32 {r['act_quant_plus_matmul_us_fp32_scale']:.2f} us, "
            f"fp16 {r['act_quant_plus_matmul_us_fp16_scale']:.2f} us, "
            f"scale bytes {r['scale_bytes_fp32']} -> {r['scale_bytes_fp16']}"
        )
    print(f"timing json: {out}")
