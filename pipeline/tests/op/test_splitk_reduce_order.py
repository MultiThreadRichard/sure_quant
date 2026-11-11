"""Bit-exact checks of the three split-K reducers' summation order.

The reducers only add: each output is fp32 sum over split slabs in ascending slab index, then one
round to fp16. A sequential torch loop in fp32 performs the same IEEE adds, so the comparison is
exact (bitwise), not a tolerance check. Order sensitivity is verified by showing that the reversed
order produces different bits on the same data, so a change of order would be caught.
"""

from __future__ import annotations

import ctypes
import functools
import os
import sys
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

PIPELINE_ROOT = Path(__file__).resolve().parents[2]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from component.paths import BUILD_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent
SHIMS = {"w4a16": HERE / "splitk_reduce_w4a16_shim.cu", "w4a4": HERE / "splitk_reduce_w4a4_shim.cu"}
# kind -> (shim, exported symbol)
REDUCERS = {
    "w4a16_gemm_reduce": ("w4a16", "splitk_reduce_gemm"),
    "w4a16_gemv_reduce": ("w4a16", "splitk_reduce_gemv"),
    "w4a4_reduce": ("w4a4", "splitk_reduce_w4a4"),
}


@functools.lru_cache(maxsize=None)
def _shim(name: str) -> ctypes.CDLL:
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0+PTX")
    build_dir = BUILD_DIR / f"splitk_reduce_{name}_shim"
    build_dir.mkdir(parents=True, exist_ok=True)
    module = cpp_extension.load(
        name=f"splitk_reduce_{name}_shim",
        sources=[str(SHIMS[name])],
        extra_cuda_cflags=["-O3"],
        extra_cflags=["-O3"],
        build_directory=str(build_dir),
        verbose=False,
    )
    lib = ctypes.CDLL(module.__file__)
    for _, symbol in REDUCERS.values():
        fn = getattr(lib, symbol, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int]
            fn.restype = None
    return lib


def run_reducer(kind: str, partial: torch.Tensor, split_k: int, total: int) -> torch.Tensor:
    shim, symbol = REDUCERS[kind]
    out = torch.empty(total, dtype=torch.float16, device=partial.device)
    getattr(_shim(shim), symbol)(partial.data_ptr(), out.data_ptr(), total, split_k)
    torch.cuda.synchronize(partial.device)
    return out


def ascending_fp32_sum(partial: torch.Tensor) -> torch.Tensor:
    acc = torch.zeros(partial.shape[1], dtype=torch.float32, device=partial.device)
    for s in range(partial.shape[0]):
        acc += partial[s]
    return acc.half()


def descending_fp32_sum(partial: torch.Tensor) -> torch.Tensor:
    acc = torch.zeros(partial.shape[1], dtype=torch.float32, device=partial.device)
    for s in reversed(range(partial.shape[0])):
        acc += partial[s]
    return acc.half()


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def make_partial(split_k: int, total: int, device: str, seed: int) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    magnitude = 10 ** (torch.rand(split_k, total, device=device, generator=g) * 6 - 3)
    return torch.randn(split_k, total, device=device, generator=g) * magnitude


@pytest.fixture(scope="module", autouse=True)
def _device(gpu):
    torch.cuda.set_device(gpu)


SPLITS = [1, 2, 3, 7, 8, 9, 16, 17, 64, 78, 156, 157]
TOTALS = [1, 63, 1000, 70001]


@pytest.mark.parametrize("kind", list(REDUCERS))
@pytest.mark.parametrize("split_k", SPLITS)
@pytest.mark.parametrize("total", TOTALS)
def test_reducer_is_ascending_fp32_sum_bitexact(gpu, kind, split_k, total):
    partial = make_partial(split_k, total, gpu, seed=split_k * 1000 + total)
    got = run_reducer(kind, partial, split_k, total)
    want = ascending_fp32_sum(partial)
    mismatch = (bits(got) != bits(want)).sum().item()
    assert mismatch == 0, f"{kind} split_k={split_k} total={total}: {mismatch} elements differ bitwise"


@pytest.mark.parametrize("kind", list(REDUCERS))
def test_reducer_is_deterministic_across_runs(gpu, kind):
    split_k, total = 78, 70001
    partial = make_partial(split_k, total, gpu, seed=7)
    first = bits(run_reducer(kind, partial, split_k, total))
    for _ in range(20):
        assert torch.equal(bits(run_reducer(kind, partial, split_k, total)), first)


@pytest.mark.parametrize("kind", list(REDUCERS))
def test_order_sensitivity_is_observable(gpu, kind):
    """If the reducer order changed, the test above would catch it: reversed order must differ."""
    split_k, total = 78, 70001
    partial = make_partial(split_k, total, gpu, seed=11)
    got = bits(run_reducer(kind, partial, split_k, total))
    reversed_bits = (bits(descending_fp32_sum(partial)) != got).sum().item()
    assert reversed_bits > 0, "random data does not discriminate the summation order"
    print(f"\n[{kind}] split_k={split_k} total={total}: reversed order differs in {reversed_bits}/{total} elements")
