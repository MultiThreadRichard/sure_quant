// act_quant_sm120.cu — fused SureQuant activation path for the opt2 W4A16 linears.
//
// For every 128-wide block of each row this computes the tensor that
// SureQuantizer.forward(x)["x_hat"] produces with per_vector_block symmetric
// quantisation:
//     z    = G(H(x))              H: sign flip + FWHT/sqrt(128), G: Givens butterfly
//     s    = max(absmax(z) * clip / qmax, eps)
//     z^   = clamp(round(z / s), qmin, qmax) * s
//     x^   = H^-1(G^-1(z^))
// One warp handles one (row, block); each lane owns four columns in registers, so
// the whole transform costs one launch and one read/write of the activations.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

namespace {

constexpr int BLK = 128;
constexpr int PAIRS = 448;                       // 7 butterfly stages x 64 pairs
constexpr float INV_SQRT_BLK = 0.08838834764831845f;
constexpr float QUANT_EPS = 1e-8f;

__device__ __forceinline__ int pair_index(int stage, int col) {
    return ((col >> (stage + 1)) << stage) | (col & ((1 << stage) - 1));
}

// g[s][r] = (cos, sin) of the pair that column lane+32r belongs to in stage s. Loading all
// 28 entries up front overlaps their global-memory latency instead of serialising it per stage.
__device__ __forceinline__ void load_angles(float2 (&g)[7][4], const float2* __restrict__ ang, int lane) {
#pragma unroll
    for (int s = 0; s < 7; ++s)
#pragma unroll
        for (int r = 0; r < 4; ++r) g[s][r] = ang[s * 64 + pair_index(s, lane + 32 * r)];
}

// Forward applies G(theta); INVERSE applies G(-theta).
template <int L, bool INVERSE>
__device__ __forceinline__ void givens_stage(float (&v)[4], const float2 (&g)[4], int lane) {
    constexpr int STRIDE = 1 << L;
    float xo[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        xo[r] = (STRIDE >= 32) ? v[r ^ (STRIDE >> 5)]
                               : __shfl_xor_sync(0xffffffffu, v[r], STRIDE);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        // p' = c p - s q and q' = s p + c q; the p side carries -s, the q side +s.
        float coef = (col & STRIDE) ? g[r].y : -g[r].y;
        if (INVERSE) coef = -coef;
        v[r] = fmaf(coef, xo[r], g[r].x * v[r]);
    }
}

// Unnormalised FWHT stage with stride H: bit set takes (a - b), bit clear takes (a + b).
template <int H>
__device__ __forceinline__ void fwht_stage(float (&v)[4], int lane) {
    float xo[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        xo[r] = (H >= 32) ? v[r ^ (H >> 5)] : __shfl_xor_sync(0xffffffffu, v[r], H);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        v[r] = (col & H) ? (xo[r] - v[r]) : (v[r] + xo[r]);
    }
}

__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    fwht_stage<1>(v, lane);
    fwht_stage<2>(v, lane);
    fwht_stage<4>(v, lane);
    fwht_stage<8>(v, lane);
    fwht_stage<16>(v, lane);
    fwht_stage<32>(v, lane);
    fwht_stage<64>(v, lane);
}

// grid = (K/128, M), block = 32 threads (one warp per row-block).
__global__ void __launch_bounds__(32)
act_rotate_quant_kernel(const __half* __restrict__ x, __half* __restrict__ y, int K,
                        const float* __restrict__ signs, const float2* __restrict__ ang,
                        float clip, int qmax) {
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    const size_t base = (size_t)blockIdx.y * K + (size_t)b * BLK;
    const float* sg = signs + b * BLK;

    float2 g[7][4];
    load_angles(g, ang + (size_t)b * PAIRS, lane);

    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        v[r] = __half2float(x[base + col]) * sg[col];
    }
    fwht128(v, lane);
#pragma unroll
    for (int r = 0; r < 4; ++r) v[r] *= INV_SQRT_BLK;

    givens_stage<0, false>(v, g[0], lane);
    givens_stage<1, false>(v, g[1], lane);
    givens_stage<2, false>(v, g[2], lane);
    givens_stage<3, false>(v, g[3], lane);
    givens_stage<4, false>(v, g[4], lane);
    givens_stage<5, false>(v, g[5], lane);
    givens_stage<6, false>(v, g[6], lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = fmaxf(amax * clip / (float)qmax, QUANT_EPS);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float q = rintf(v[r] / scale);
        q = fminf(fmaxf(q, (float)(-qmax - 1)), (float)qmax);
        v[r] = q * scale;
    }

    givens_stage<6, true>(v, g[6], lane);
    givens_stage<5, true>(v, g[5], lane);
    givens_stage<4, true>(v, g[4], lane);
    givens_stage<3, true>(v, g[3], lane);
    givens_stage<2, true>(v, g[2], lane);
    givens_stage<1, true>(v, g[1], lane);
    givens_stage<0, true>(v, g[0], lane);

    fwht128(v, lane);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        y[base + col] = __float2half(v[r] * (sg[col] * INV_SQRT_BLK));
    }
}

}  // namespace

// x [M,K] fp16, signs [K/128,128] fp32, ang [K/128,448,2] fp32 (cos, sin of theta).
torch::Tensor act_rotate_quant_sm120(torch::Tensor x, torch::Tensor signs, torch::Tensor ang,
                                     double clip, int64_t qmax) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kHalf, "x must be fp16 [M,K] on CUDA");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % BLK == 0, "K must be a multiple of 128");
    TORCH_CHECK(M < 65536, "M must be < 65536 (grid.y limit)");
    const int64_t nb = K / BLK;
    TORCH_CHECK(signs.is_cuda() && signs.scalar_type() == at::kFloat && signs.is_contiguous() &&
                    signs.dim() == 2 && signs.size(0) == nb && signs.size(1) == BLK,
                "signs must be contiguous fp32 [K/128,128]");
    TORCH_CHECK(ang.is_cuda() && ang.scalar_type() == at::kFloat && ang.is_contiguous() &&
                    ang.dim() == 3 && ang.size(0) == nb && ang.size(1) == PAIRS && ang.size(2) == 2,
                "ang must be contiguous fp32 [K/128,448,2]");

    auto y = torch::empty_like(x);
    if (M == 0) return y;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)nb, (unsigned)M);
    act_rotate_quant_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), (int)K,
        signs.data_ptr<float>(), reinterpret_cast<const float2*>(ang.data_ptr<float>()),
        (float)clip, (int)qmax);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("act_rotate_quant_sm120", &act_rotate_quant_sm120,
          "Fused SureQuant activation rotate + per-block int4 fake quant + inverse rotate");
}
