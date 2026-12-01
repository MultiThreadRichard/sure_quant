// [NOT ENABLED] Experimental fused decode path for the integer W4A4 linear (layout k128_int4_v2), M = 1 only.
// Measured about 2x slower than act_quant_int4 + w4a4_gemv_stream (10.3 vs 5.4 ms per token): each CTA
// re-quantizes the whole activation row. Kept for reference; loader keeps FUSED_QWEN_DECODE = False.
// See pipeline/doc/exp_op_qwen.md section 7.10.
//
// One CTA computes N_CTA = 16 output rows. It first rotates and quantizes the single activation row
// into shared memory (one warp per 128-block, the same arithmetic as act_rotate_quant_int4_kernel in
// w4a4_int_sm120.cu), then runs the stream GEMV over the packed weight with the same lane mapping and
// reduction order as w4a4_gemv_stream_kernel. The result is therefore bit-identical to
// act_quant_int4 followed by w4a4_gemv_stream for M = 1, while saving one kernel launch and one
// round trip of q and s through global memory per linear.
//
// This file is new; the helpers below are copies of the ones in w4a4_int_sm120.cu so that the existing
// extension (used by LLaVA) stays untouched.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int BLK = 128;
constexpr int WIN = 32;
constexpr int PAIRS = 448;  // 7 butterfly stages x 64 pairs
constexpr float INV_SQRT_BLK = 0.08838834764831845f;
constexpr float QUANT_EPS = 1e-8f;

constexpr int FUSED_WARPS = 16;
constexpr int FUSED_THREADS = FUSED_WARPS * 32;
constexpr int FUSED_UNROLL = 4;
constexpr size_t FUSED_MAX_SMEM = 48 * 1024;  // static-default limit; no cudaFuncSetAttribute needed

__device__ __forceinline__ int pair_index(int stage, int col) {
    return ((col >> (stage + 1)) << stage) | (col & ((1 << stage) - 1));
}

__device__ __forceinline__ void load_angles(float2 (&g)[7][4], const float2* __restrict__ ang, int lane) {
#pragma unroll
    for (int s = 0; s < 7; ++s)
#pragma unroll
        for (int r = 0; r < 4; ++r) g[s][r] = ang[s * 64 + pair_index(s, lane + 32 * r)];
}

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
        float coef = (col & STRIDE) ? g[r].y : -g[r].y;
        if (INVERSE) coef = -coef;
        v[r] = fmaf(coef, xo[r], g[r].x * v[r]);
    }
}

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

// 32 offset-binary nibbles (one window, 16 bytes) -> 8 dp4a operands, operand j = columns 4j..4j+3.
__device__ __forceinline__ void expand_nibbles(uint4 w, int (&u)[8]) {
    const unsigned words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned lo = words[i] & 0x0F0F0F0Fu;
        const unsigned hi = (words[i] >> 4) & 0x0F0F0F0Fu;
        u[2 * i] = (int)__byte_perm(lo, hi, 0x5140);
        u[2 * i + 1] = (int)__byte_perm(lo, hi, 0x7362);
    }
}

// One warp rotates and quantizes 128-block b of the activation row into sq (int8) and ss (scale).
// Arithmetic is the per-block body of act_rotate_quant_int4_kernel with m = 0.
__device__ __forceinline__ void rotate_quant_block(const __half* __restrict__ x, int b,
                                                   const float* __restrict__ signs,
                                                   const float2* __restrict__ ang, float clip, int qmax,
                                                   int8_t* sq, float* ss, int lane) {
    float2 g[7][4];
    load_angles(g, ang + (size_t)b * PAIRS, lane);

    const float* sg = signs + b * BLK;
    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        v[r] = __half2float(x[b * BLK + col]) * sg[col];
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
        sq[b * BLK + lane + 32 * r] = (int8_t)(int)q;
    }
    if (lane == 0) ss[b] = scale;
}

// grid = (N / 16), block = 512. Stage 1 quantizes the activation row into shared memory; stage 2 is the
// M = 1 body of w4a4_gemv_stream_kernel (same loads, dp4a order and final reduction).
template <bool ASYM>
__global__ void __launch_bounds__(FUSED_THREADS)
w4a4_qwen_fused_gemv_kernel(const __half* __restrict__ x, const float* __restrict__ signs,
                            const float2* __restrict__ ang, float clip, int qmax,
                            const uint8_t* __restrict__ wpk, const __half* __restrict__ wsc,
                            const int8_t* __restrict__ wzp, __half* __restrict__ y, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = K / BLK;
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + K);
    const int iters = (nb + 7) / 8;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * FUSED_WARPS + warp;
    const bool row_ok = n < N;
    const size_t row = row_ok ? (size_t)n : 0;
    const uint8_t* wrow = wpk + row * (K / 2);
    const __half* srow = wsc + row * nb;
    const int8_t* zrow = ASYM ? wzp + row * nb : nullptr;

    uint4 wv[FUSED_UNROLL];
    float sw[FUSED_UNROLL];
    int zw[FUSED_UNROLL];
    const auto load_batch = [&](int it0) {
#pragma unroll
        for (int u = 0; u < FUSED_UNROLL; ++u) {
            const int it = it0 + u;
            const int kb = it * 8 + (lane >> 2);
            wv[u] = make_uint4(0, 0, 0, 0);
            sw[u] = 0.f;
            zw[u] = 0;
            if (row_ok && it < iters && kb < nb) {
                wv[u] = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)(it * 32 + lane) * 16));
                sw[u] = __half2float(srow[kb]);
                if (ASYM) zw[u] = zrow[kb];
            }
        }
    };
    load_batch(0);  // weight loads are issued before the activation stage to hide their latency

    for (int b = warp; b < nb; b += FUSED_WARPS) rotate_quant_block(x, b, signs, ang, clip, qmax, sq, ss, lane);
    __syncthreads();
    if (!row_ok) return;

    float acc = 0.f;
    for (int it0 = 0; it0 < iters; it0 += FUSED_UNROLL) {
        if (it0 > 0) load_batch(it0);
#pragma unroll
        for (int u = 0; u < FUSED_UNROLL; ++u) {
            const int it = it0 + u;
            if (it < iters) {
                const int kb = it * 8 + (lane >> 2);
                const bool valid = kb < nb;
                const int gw = it * 32 + lane;
                const int corr = 8 + zw[u];
                int uw[8];
                expand_nibbles(wv[u], uw);
                if (valid) {
                    const int4 q0 = *reinterpret_cast<const int4*>(sq + gw * WIN);
                    const int4 q1 = *reinterpret_cast<const int4*>(sq + gw * WIN + 16);
                    const int qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                    int dot = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot = __dp4a(qv[j], uw[j], dot);
                    int wsum = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) wsum = __dp4a(qv[j], 0x01010101, wsum);
                    acc += (float)(dot - corr * wsum) * ss[kb] * sw[u];
                }
            }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[n] = __float2half(acc);
}

}  // namespace

// x [1,K] fp16 (contiguous), signs fp32 [K/128,128], ang fp32 [K/128,448,2], packed uint8 [N,K/2],
// scale fp16 [N,K/128], optional zero int8 [N,K/128]. Returns y [1,N] fp16.
torch::Tensor w4a4_qwen_fused_gemv_sm120(torch::Tensor x, torch::Tensor signs, torch::Tensor ang, double clip,
                                         int64_t qmax, torch::Tensor packed, torch::Tensor scale,
                                         const c10::optional<torch::Tensor>& zero) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 && x.size(0) == 1 &&
                    x.is_contiguous(), "x must be contiguous fp16 [1,K] on CUDA");
    const int64_t K = x.size(1);
    TORCH_CHECK(K % BLK == 0, "K must be a multiple of 128");
    const int64_t nb = K / BLK;
    const int64_t smem = K + nb * (int64_t)sizeof(float);
    TORCH_CHECK(smem <= (int64_t)FUSED_MAX_SMEM, "fused gemv: activation row does not fit in shared memory");
    TORCH_CHECK(signs.is_cuda() && signs.scalar_type() == at::kFloat && signs.is_contiguous() &&
                    signs.dim() == 2 && signs.size(0) == nb && signs.size(1) == BLK,
                "signs must be contiguous fp32 [K/128,128]");
    TORCH_CHECK(ang.is_cuda() && ang.scalar_type() == at::kFloat && ang.is_contiguous() &&
                    ang.dim() == 3 && ang.size(0) == nb && ang.size(1) == PAIRS && ang.size(2) == 2,
                "ang must be contiguous fp32 [K/128,448,2]");
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kByte && packed.is_contiguous() &&
                    packed.dim() == 2 && packed.size(1) == K / 2, "packed must be contiguous uint8 [N,K/2]");
    const int64_t N = packed.size(0);
    TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kHalf && scale.is_contiguous() &&
                    scale.dim() == 2 && scale.size(0) == N && scale.size(1) == nb,
                "scale must be contiguous fp16 [N,K/128]");
    const int8_t* zp = nullptr;
    if (zero.has_value()) {
        const auto& z = *zero;
        TORCH_CHECK(z.is_cuda() && z.scalar_type() == at::kChar && z.is_contiguous() && z.dim() == 2 &&
                        z.size(0) == N && z.size(1) == nb, "zero must be contiguous int8 [N,K/128]");
        zp = z.data_ptr<int8_t>();
    }

    auto y = torch::empty({1, N}, x.options());
    if (N > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grid((unsigned)((N + FUSED_WARPS - 1) / FUSED_WARPS));
        const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
        const auto* sp = reinterpret_cast<const __half*>(scale.data_ptr<at::Half>());
        auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
        const auto* ap = reinterpret_cast<const float2*>(ang.data_ptr<float>());
        if (zp != nullptr) {
            w4a4_qwen_fused_gemv_kernel<true><<<grid, FUSED_THREADS, (size_t)smem, stream>>>(
                xp, signs.data_ptr<float>(), ap, (float)clip, (int)qmax, packed.data_ptr<uint8_t>(), sp, zp,
                yp, (int)N, (int)K);
        } else {
            w4a4_qwen_fused_gemv_kernel<false><<<grid, FUSED_THREADS, (size_t)smem, stream>>>(
                xp, signs.data_ptr<float>(), ap, (float)clip, (int)qmax, packed.data_ptr<uint8_t>(), sp, nullptr,
                yp, (int)N, (int)K);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a4_qwen_fused_gemv_sm120", &w4a4_qwen_fused_gemv_sm120,
          "fused act rotate-quant + W4A4 stream GEMV, M = 1");
}
