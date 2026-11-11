// w4a4_int_sm120.cu — integer W4A4 path for the opt2 SM120 linears.
//
// Activation: SureQuant rotation G(H(x)) followed by symmetric int4 quantisation per
// (row, 128-column block). Outputs int8 codes Q [M,K], fp32 block scales S [M,K/128] and
// per-32-column window sums WS [M,K/32] (int16).
// Weight: offset-binary nibbles u = q + 8 (low nibble = even column) with fp16 block scales
// [N,K/128]. Asymmetric weights add an int8 zero point zw [N,K/128] (dequantised w = s * (q - zw)),
// so sum_k a_k (q_k - zw) = sum_k a_k u_k - (8 + zw) * sum_k a_k over each block.
//   GEMV (decode, M <= 8): warp per output row, dp4a over 32-column windows.
//   GEMM (prefill):        s8 MMA m16n8k32, CTA tile 64x64, one 128-column block per k step,
//                          two shared-memory stages.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace {

constexpr int BLK = 128;
constexpr int WIN = 32;
constexpr int PAIRS = 448;                       // 7 butterfly stages x 64 pairs
constexpr float INV_SQRT_BLK = 0.08838834764831845f;
constexpr float QUANT_EPS = 1e-8f;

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

// grid = (K/128, M), block = 32 threads (one warp per row-block).
__global__ void __launch_bounds__(32)
act_rotate_quant_int4_kernel(const __half* __restrict__ x, int8_t* __restrict__ q_out,
                             float* __restrict__ s_out, int16_t* __restrict__ ws_out, int K,
                             const float* __restrict__ signs, const float2* __restrict__ ang,
                             float clip, int qmax) {
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int nb = K / BLK;
    const size_t base = (size_t)m * K + (size_t)b * BLK;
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

    int qi[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float q = rintf(v[r] / scale);
        q = fminf(fmaxf(q, (float)(-qmax - 1)), (float)qmax);
        qi[r] = (int)q;
        q_out[base + lane + 32 * r] = (int8_t)qi[r];
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int wsum = __reduce_add_sync(0xffffffffu, qi[r]);
        if (lane == 0) ws_out[(size_t)m * (K / WIN) + b * 4 + r] = (int16_t)wsum;
    }
    if (lane == 0) s_out[(size_t)m * nb + b] = scale;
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

constexpr int GEMV_WARPS = 16;
constexpr int GEMV_THREADS = GEMV_WARPS * 32;
constexpr int GEMV_MAX_M = 8;
constexpr int GEMV_UNROLL = 4;
constexpr size_t GEMV_MAX_SMEM = 96 * 1024;

// grid = (N/16), block = 512. The CTA stages the M activation rows and their block scales in shared
// memory once. Lane l owns window it*32 + l, and each window's integer dot is scaled by its block scale
// before accumulation, so the only cross-lane reduction is the final one. Window sums come from dp4a
// against 0x01010101 on the staged rows; reading precomputed sums from memory was slower.
template <bool ASYM>
__global__ void __launch_bounds__(GEMV_THREADS)
w4a4_gemv_stream_kernel(const int8_t* __restrict__ q, const float* __restrict__ s,
                        const uint8_t* __restrict__ wpk, const __half* __restrict__ wsc,
                        const int8_t* __restrict__ wzp, __half* __restrict__ y, int M, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = K / BLK;
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + (size_t)M * K);
    const int iters = (nb + 7) / 8;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * GEMV_WARPS + warp;
    const bool row_ok = n < N;
    const size_t row = row_ok ? (size_t)n : 0;
    const uint8_t* wrow = wpk + row * (K / 2);
    const __half* srow = wsc + row * nb;
    const int8_t* zrow = ASYM ? wzp + row * nb : nullptr;

    uint4 wv[GEMV_UNROLL];
    float sw[GEMV_UNROLL];
    int zw[GEMV_UNROLL];
    const auto load_batch = [&](int it0) {
#pragma unroll
        for (int u = 0; u < GEMV_UNROLL; ++u) {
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
    load_batch(0);

    for (int i = threadIdx.x; i < M * K / 16; i += GEMV_THREADS)
        reinterpret_cast<uint4*>(sq)[i] = reinterpret_cast<const uint4*>(q)[i];
    for (int i = threadIdx.x; i < M * nb; i += GEMV_THREADS) ss[i] = s[i];
    __syncthreads();
    if (!row_ok) return;

    float acc[GEMV_MAX_M];
#pragma unroll
    for (int m = 0; m < GEMV_MAX_M; ++m) acc[m] = 0.f;

    for (int it0 = 0; it0 < iters; it0 += GEMV_UNROLL) {
        if (it0 > 0) load_batch(it0);
#pragma unroll
        for (int u = 0; u < GEMV_UNROLL; ++u) {
            const int it = it0 + u;
            if (it < iters) {
                const int kb = it * 8 + (lane >> 2);
                const bool valid = kb < nb;
                const int gw = it * 32 + lane;
                const int corr = 8 + zw[u];
                int uw[8];
                expand_nibbles(wv[u], uw);
#pragma unroll
                for (int m = 0; m < GEMV_MAX_M; ++m) {
                    if (m < M && valid) {
                        const int4 q0 = *reinterpret_cast<const int4*>(sq + m * K + gw * WIN);
                        const int4 q1 = *reinterpret_cast<const int4*>(sq + m * K + gw * WIN + 16);
                        const int qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                        int dot = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) dot = __dp4a(qv[j], uw[j], dot);
                        int wsum = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) wsum = __dp4a(qv[j], 0x01010101, wsum);
                        acc[m] += (float)(dot - corr * wsum) * ss[m * nb + kb] * sw[u];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < GEMV_MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t)m * N + n] = __float2half(v);
        }
    }
}

constexpr int GEMM_BM = 64;
constexpr int GEMM_BN = 64;
constexpr int GEMM_THREADS = 128;
constexpr int SMEM_LD = BLK + 16;  // 16-byte row padding keeps fragment word reads conflict-free

__device__ __forceinline__ void mma_s8_m16n8k32(int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// grid = (N/64, ceil(M/64)), block = 128 (4 warps as 2x2, each warp 32x32).
// Two shared-memory stages: the MMAs for block kb read stage kb&1 while the global loads for block
// kb+1 are in registers and are written to the other stage after the MMAs.
template <bool ASYM>
__global__ void __launch_bounds__(GEMM_THREADS)
w4a4_gemm_tc_kernel(const int8_t* __restrict__ q, const float* __restrict__ s,
                    const int16_t* __restrict__ ws, const uint8_t* __restrict__ wpk,
                    const __half* __restrict__ wsc, const int8_t* __restrict__ wzp,
                    __half* __restrict__ y, int M, int N, int K) {
    __shared__ __align__(16) int8_t sA[2][GEMM_BM * SMEM_LD];
    __shared__ __align__(16) int8_t sB[2][GEMM_BN * SMEM_LD];
    __shared__ float sS[2][GEMM_BM];
    __shared__ int sBS[2][GEMM_BM];
    __shared__ float sW[2][GEMM_BN];
    __shared__ int sZ[2][GEMM_BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int m0 = blockIdx.y * GEMM_BM;
    const int n0 = blockIdx.x * GEMM_BN;
    const int nb = K / BLK;
    const int nw = K / WIN;

    int4 ra[4];
    uint4 rb[2];
    float rs = 0.f;
    float rw = 0.f;
    int rbs = 0;
    int rz = 0;

    const auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * GEMM_THREADS;
            const int r = c >> 3;
            const int ch = c & 7;
            ra[i] = make_int4(0, 0, 0, 0);
            if (m0 + r < M) ra[i] = *reinterpret_cast<const int4*>(q + (size_t)(m0 + r) * K + kb * BLK + ch * 16);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * GEMM_THREADS;
            const int r = c >> 2;
            const int sub = c & 3;
            rb[i] = __ldg(reinterpret_cast<const uint4*>(wpk + (size_t)(n0 + r) * (K / 2) + kb * 64 + sub * 16));
        }
        if (tid < GEMM_BM) {
            const int row = m0 + tid;
            rs = 0.f;
            rbs = 0;
            if (row < M) {
                rs = s[(size_t)row * nb + kb];
#pragma unroll
                for (int i = 0; i < 4; ++i) rbs += ws[(size_t)row * nw + kb * 4 + i];
            }
            rw = __half2float(wsc[(size_t)(n0 + tid) * nb + kb]);
            rz = ASYM ? wzp[(size_t)(n0 + tid) * nb + kb] : 0;
        }
    };

    const auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * GEMM_THREADS;
            const int r = c >> 3;
            const int ch = c & 7;
            *reinterpret_cast<int4*>(sA[buf] + r * SMEM_LD + ch * 16) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * GEMM_THREADS;
            const int r = c >> 2;
            const int sub = c & 3;
            int u[8];
            expand_nibbles(rb[i], u);
            int4* dst = reinterpret_cast<int4*>(sB[buf] + r * SMEM_LD + sub * 32);
            dst[0] = make_int4(u[0], u[1], u[2], u[3]);
            dst[1] = make_int4(u[4], u[5], u[6], u[7]);
        }
        if (tid < GEMM_BM) {
            sS[buf][tid] = rs;
            sBS[buf][tid] = rbs;
            sW[buf][tid] = rw;
            sZ[buf][tid] = rz;
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.f;

    fetch(0);
    store(0);
    __syncthreads();

    int buf = 0;
    for (int kb = 0; kb < nb; ++kb) {
        const bool more = kb + 1 < nb;
        if (more) fetch(kb + 1);

        int dp[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) dp[mt][nt][i] = 0;

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned af[2][4];
            unsigned bf[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = wm * 32 + mt * 16 + g;
                const int r1 = r0 + 8;
                af[mt][0] = *reinterpret_cast<const unsigned*>(sA[buf] + r0 * SMEM_LD + ks * 32 + 4 * t);
                af[mt][1] = *reinterpret_cast<const unsigned*>(sA[buf] + r1 * SMEM_LD + ks * 32 + 4 * t);
                af[mt][2] = *reinterpret_cast<const unsigned*>(sA[buf] + r0 * SMEM_LD + ks * 32 + 16 + 4 * t);
                af[mt][3] = *reinterpret_cast<const unsigned*>(sA[buf] + r1 * SMEM_LD + ks * 32 + 16 + 4 * t);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = wn * 32 + nt * 8 + g;
                bf[nt][0] = *reinterpret_cast<const unsigned*>(sB[buf] + col * SMEM_LD + ks * 32 + 4 * t);
                bf[nt][1] = *reinterpret_cast<const unsigned*>(sB[buf] + col * SMEM_LD + ks * 32 + 16 + 4 * t);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_s8_m16n8k32(dp[mt][nt], af[mt], bf[nt]);
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = wm * 32 + mt * 16 + g + ((i >> 1) * 8);
                    const int cc = wn * 32 + nt * 8 + 2 * t + (i & 1);
                    const int corr = 8 + (ASYM ? sZ[buf][cc] : 0);
                    const float dot = (float)(dp[mt][nt][i] - corr * sBS[buf][r]);
                    acc[mt][nt][i] += sS[buf][r] * sW[buf][cc] * dot;
                }

        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = m0 + wm * 32 + mt * 16 + g + ((i >> 1) * 8);
                const int cc = n0 + wn * 32 + nt * 8 + 2 * t + (i & 1);
                if (r < M) y[(size_t)r * N + cc] = __float2half(acc[mt][nt][i]);
            }
}

template <bool ASYM>
void launch_gemv(const int8_t* q, const float* s, const uint8_t* packed, const __half* scale, const int8_t* zero,
                 __half* y, int M, int N, int K, size_t smem, cudaStream_t stream) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(w4a4_gemv_stream_kernel<ASYM>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GEMV_MAX_SMEM));
    const unsigned grid = (unsigned)((N + GEMV_WARPS - 1) / GEMV_WARPS);
    w4a4_gemv_stream_kernel<ASYM><<<grid, GEMV_THREADS, smem, stream>>>(q, s, packed, scale, zero, y, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool ASYM>
void launch_gemm(const int8_t* q, const float* s, const int16_t* ws, const uint8_t* packed,
                 const __half* scale, const int8_t* zero, __half* y, int M, int N, int K, cudaStream_t stream) {
    dim3 grid((unsigned)(N / GEMM_BN), (unsigned)((M + GEMM_BM - 1) / GEMM_BM));
    w4a4_gemm_tc_kernel<ASYM><<<grid, GEMM_THREADS, 0, stream>>>(q, s, ws, packed, scale, zero, y, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// x [M,K] fp16, signs [K/128,128] fp32, ang [K/128,448,2] fp32 (cos, sin of theta).
// Returns Q [M,K] int8, S [M,K/128] fp32, WS [M,K/32] int16.
std::vector<torch::Tensor> act_quant_int4_sm120(torch::Tensor x, torch::Tensor signs, torch::Tensor ang,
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

    auto q = torch::empty({M, K}, x.options().dtype(at::kChar));
    auto s = torch::empty({M, nb}, x.options().dtype(at::kFloat));
    auto ws = torch::empty({M, K / WIN}, x.options().dtype(at::kShort));
    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 grid((unsigned)nb, (unsigned)M);
        act_rotate_quant_int4_kernel<<<grid, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), q.data_ptr<int8_t>(),
            s.data_ptr<float>(), ws.data_ptr<int16_t>(), (int)K, signs.data_ptr<float>(),
            reinterpret_cast<const float2*>(ang.data_ptr<float>()), (float)clip, (int)qmax);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, s, ws};
}

// q [M,K] int8, s [M,K/128] fp32, packed [N,K/2] uint8 (offset-binary), scale [N,K/128] fp16,
// optional zero point [N,K/128] int8. Returns [M,N] fp16. Requires 1 <= M <= 8 and M*(K + 4K/128) bytes
// of shared memory <= 96 KiB.
torch::Tensor w4a4_gemv_stream_sm120(torch::Tensor q, torch::Tensor s, torch::Tensor packed,
                                     torch::Tensor scale, const c10::optional<torch::Tensor>& zero) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kChar && q.dim() == 2 && q.is_contiguous(),
                "q must be contiguous int8 [M,K] on CUDA");
    const int64_t M = q.size(0);
    const int64_t K = q.size(1);
    TORCH_CHECK(M >= 1 && M <= GEMV_MAX_M, "gemv_stream requires 1 <= M <= 8");
    TORCH_CHECK(K % BLK == 0, "K must be a multiple of 128");
    const int64_t nb = K / BLK;
    const int64_t smem = M * K + M * nb * (int64_t)sizeof(float);
    TORCH_CHECK(smem <= (int64_t)GEMV_MAX_SMEM, "gemv_stream: activation rows do not fit in shared memory");
    TORCH_CHECK(s.is_cuda() && s.scalar_type() == at::kFloat && s.is_contiguous() && s.dim() == 2 &&
                    s.size(0) == M && s.size(1) == nb, "s must be contiguous fp32 [M,K/128]");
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

    auto y = torch::empty({M, N}, q.options().dtype(at::kHalf));
    if (N > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
        const auto* sp = reinterpret_cast<const __half*>(scale.data_ptr<at::Half>());
        if (zp != nullptr)
            launch_gemv<true>(q.data_ptr<int8_t>(), s.data_ptr<float>(), packed.data_ptr<uint8_t>(), sp, zp, yp,
                              (int)M, (int)N, (int)K, (size_t)smem, stream);
        else
            launch_gemv<false>(q.data_ptr<int8_t>(), s.data_ptr<float>(), packed.data_ptr<uint8_t>(), sp, zp, yp,
                               (int)M, (int)N, (int)K, (size_t)smem, stream);
    }
    return y;
}

// Same operands as the GEMV. Requires N % 64 == 0. Returns [M,N] fp16 for any M >= 1.
torch::Tensor w4a4_gemm_tc_sm120(torch::Tensor q, torch::Tensor s, torch::Tensor ws, torch::Tensor packed,
                                 torch::Tensor scale, const c10::optional<torch::Tensor>& zero) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kChar && q.dim() == 2 && q.is_contiguous(),
                "q must be contiguous int8 [M,K] on CUDA");
    const int64_t M = q.size(0);
    const int64_t K = q.size(1);
    TORCH_CHECK(K % BLK == 0, "K must be a multiple of 128");
    const int64_t nb = K / BLK;
    const int64_t nw = K / WIN;
    TORCH_CHECK(s.is_cuda() && s.scalar_type() == at::kFloat && s.is_contiguous() && s.dim() == 2 &&
                    s.size(0) == M && s.size(1) == nb, "s must be contiguous fp32 [M,K/128]");
    TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == at::kShort && ws.is_contiguous() && ws.dim() == 2 &&
                    ws.size(0) == M && ws.size(1) == nw, "ws must be contiguous int16 [M,K/32]");
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kByte && packed.is_contiguous() &&
                    packed.dim() == 2 && packed.size(1) == K / 2, "packed must be contiguous uint8 [N,K/2]");
    const int64_t N = packed.size(0);
    TORCH_CHECK(N % GEMM_BN == 0, "N must be a multiple of 64");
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

    auto y = torch::empty({M, N}, q.options().dtype(at::kHalf));
    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
        const auto* sp = reinterpret_cast<const __half*>(scale.data_ptr<at::Half>());
        if (zp != nullptr)
            launch_gemm<true>(q.data_ptr<int8_t>(), s.data_ptr<float>(), ws.data_ptr<int16_t>(),
                              packed.data_ptr<uint8_t>(), sp, zp, yp, (int)M, (int)N, (int)K, stream);
        else
            launch_gemm<false>(q.data_ptr<int8_t>(), s.data_ptr<float>(), ws.data_ptr<int16_t>(),
                               packed.data_ptr<uint8_t>(), sp, zp, yp, (int)M, (int)N, (int)K, stream);
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("act_quant_int4_sm120", &act_quant_int4_sm120,
          "Fused SureQuant activation rotate + int4 quant; returns int8 codes, block scales, window sums");
    m.def("w4a4_gemv_stream_sm120", &w4a4_gemv_stream_sm120,
          "W4A4 integer GEMV (decode, M <= 8) with optional int8 zero point");
    m.def("w4a4_gemm_tc_sm120", &w4a4_gemm_tc_sm120,
          "W4A4 integer GEMM (prefill) with s8 tensor-core MMA and optional int8 zero point");
}
