// w4a4_sm120_ops.cu -- decode GEMV for the W4A4 linears with the SureQuant activation
// transform folded into the streaming W4A16 GEMV.
//
// Each split-K CTA rebuilds, in shared memory, the 128-wide activation blocks that its K
// slice touches (one warp per row and block, the act_quant_sm120 transform), so the
// rotated activations never round-trip through global memory. A block that straddles a
// slice boundary is rebuilt by both neighbours, and each keeps only its own rows.
//
// The result equals act_rotate_quant_sm120 followed by w4a16_gemv_sm120 bit for bit: the
// fp16 activations, the split-K partition, the column tiling and the per-row accumulation
// order are all the same. The inverse rotation stays in inverse_rotate_sm120.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int BLK = 128;
constexpr int PAIRS = 448;                       // 7 butterfly stages x 64 pairs
constexpr float INV_SQRT_BLK = 0.08838834764831845f;
constexpr float QUANT_EPS = 1e-8f;

constexpr int THREADS = 256;                     // same CTA shape as w4a16_gemv_sm120
constexpr int COLS = 4;
constexpr int BN = THREADS * COLS;
constexpr int SBLK = BN / BLK;
constexpr int PF = 16;
constexpr int RBATCH = 8;
constexpr int RED_THREADS = 64;
constexpr int SPLIT_COLS = 8;                    // split-K is partitioned for 8 columns per thread
constexpr int SM_COUNT_TARGET = 156;
constexpr int MAX_ROWS = 4;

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

// x_hat for one row's 128-wide block, written as fp16 to `out`; identical to act_quant_sm120.
__device__ __forceinline__ void rotate_block(const __half* __restrict__ x, __half* __restrict__ out,
                                             const float* __restrict__ sg,
                                             const float2* __restrict__ ang, int lane,
                                             float clip, int qmax) {
    float2 g[7][4];
    load_angles(g, ang, lane);

    float v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        v[r] = __half2float(x[col]) * sg[col];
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
        out[col] = __float2half(v[r] * (sg[col] * INV_SQRT_BLK));
    }
}

__device__ __forceinline__ uint32_t load_packed(const uint8_t* bp) {
    return (uint32_t)*reinterpret_cast<const uint16_t*>(bp);
}

template <int MAXM>
__device__ __forceinline__ void accumulate(float (&acc)[MAXM][COLS], uint32_t packed, float sc,
                                           const __half (&xs)[MAXM][BLK], int i) {
    float w[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int nib = (int)((packed >> (4 * c)) & 0x0Fu);
        w[c] = (float)(nib < 8 ? nib : nib - 16) * sc;
    }
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        const float xv = __half2float(xs[m][i]);
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[m][c] = fmaf(xv, w[c], acc[m][c]);
    }
}

__device__ __forceinline__ void load_group(uint32_t (&pk)[PF], const uint8_t* bcol, int rowbytes,
                                           int klen, int i0) {
#pragma unroll
    for (int u = 0; u < PF; ++u)
        pk[u] = load_packed(bcol + (size_t)min(i0 + u, klen - 1) * rowbytes);
}

template <int MAXM>
__device__ __forceinline__ void consume_group(float (&acc)[MAXM][COLS], const uint32_t (&pk)[PF],
                                              const float* sc, const __half (&xs)[MAXM][BLK],
                                              int lo, int i0, int klen) {
#pragma unroll
    for (int u = 0; u < PF; ++u)
        if (i0 + u < klen) accumulate<MAXM>(acc, pk[u], sc[lo + i0 + u], xs, lo + i0 + u);
}

// grid = (N/BN, split_k), block = THREADS. blockIdx.y owns K rows [kbegin, kend) and slab
// blockIdx.y of `partial`; the reducer sums the slabs.
template <int MAXM>
__global__ void __launch_bounds__(THREADS)
w4a4_gemv_kernel(const __half* __restrict__ X, const float* __restrict__ signs,
                 const float2* __restrict__ ang, const uint8_t* __restrict__ B_packed,
                 const float* __restrict__ scale, float* __restrict__ partial,
                 int N, int K, int split_k, float clip, int qmax) {
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int split_idx = blockIdx.y;
    const int col = min(blockIdx.x * BN + t * COLS, N - COLS);
    const int nbyte = col >> 1;
    const int blkbase = (blockIdx.x * BN) >> 7;
    const int sblk = (col >> 7) - blkbase;
    const int nb128 = N >> 7;
    const int rowbytes = N / 2;

    const int kper = (K + split_k - 1) / split_k;
    const int kbegin = split_idx * kper;
    const int kend = min(kbegin + kper, K);
    const int kb0 = kbegin / BLK;
    const int kb1 = (kend > kbegin) ? (kend + BLK - 1) / BLK : kb0;

    __shared__ __half s_x[MAXM][BLK];
    __shared__ float s_sc[SBLK][BLK];

    float acc[MAXM][COLS];
#pragma unroll
    for (int m = 0; m < MAXM; ++m)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[m][c] = 0.0f;

    for (int kb = kb0; kb < kb1; ++kb) {
        const int lo = max(kb * BLK, kbegin) - kb * BLK;
        const int hi = min(kb * BLK + BLK, kend) - kb * BLK;
        const int klen = hi - lo;
        const uint8_t* bcol = B_packed + (size_t)(kb * BLK + lo) * rowbytes + nbyte;

        __syncthreads();
        uint32_t pk[PF], pn[PF];
        load_group(pk, bcol, rowbytes, klen, 0);
        if (warp < MAXM)
            rotate_block(X + (size_t)warp * K + kb * BLK, s_x[warp], signs + kb * BLK,
                         ang + (size_t)kb * PAIRS, lane, clip, qmax);
#pragma unroll
        for (int b = 0; b < SBLK; ++b) {
            const int gb = blkbase + b;
            const bool live = gb < nb128;
            for (int i = lo + t; i < hi; i += THREADS)
                s_sc[b][i] = live ? scale[(size_t)(kb * BLK + i) * nb128 + gb] : 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < klen; i += PF) {
            if (i + PF < klen) load_group(pn, bcol, rowbytes, klen, i + PF);
            consume_group<MAXM>(acc, pk, s_sc[sblk], s_x, lo, i, klen);
#pragma unroll
            for (int u = 0; u < PF; ++u) pk[u] = pn[u];
        }
    }

    const bool in_range = (blockIdx.x * BN + (t + 1) * COLS) <= N;
    if (in_range) {
        float* out = partial + (size_t)split_idx * MAXM * N;
#pragma unroll
        for (int m = 0; m < MAXM; ++m)
#pragma unroll
            for (int c = 0; c < COLS; ++c) out[(size_t)m * N + col + c] = acc[m][c];
    }
}

__global__ void w4a4_reduce_kernel(const float* __restrict__ P, __half* __restrict__ Y, long total,
                                   int split_k) {
    for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        float a = 0.0f;
        int s = 0;
        for (; s + RBATCH <= split_k; s += RBATCH) {
            float p[RBATCH];
#pragma unroll
            for (int u = 0; u < RBATCH; ++u) p[u] = P[(size_t)(s + u) * total + idx];
#pragma unroll
            for (int u = 0; u < RBATCH; ++u) a += p[u];
        }
        if (s < split_k) {
            float p[RBATCH];
#pragma unroll
            for (int u = 0; u < RBATCH; ++u) p[u] = P[(size_t)min(s + u, split_k - 1) * total + idx];
#pragma unroll
            for (int u = 0; u < RBATCH; ++u)
                if (s + u < split_k) a += p[u];
        }
        Y[idx] = __float2half(a);
    }
}

// Same partition as w4a16_sm120_ops_opt2's stream_split_k(N, K, 8).
int split_k_for(int N, int K) {
    const int nblocks_n = std::max(1, N / (THREADS * SPLIT_COLS));
    int split_k = 1;
    if (nblocks_n < SM_COUNT_TARGET) {
        split_k = (SM_COUNT_TARGET + nblocks_n - 1) / nblocks_n;
        split_k = std::min(split_k, std::max(1, K / 64));
    }
    return split_k;
}

}  // namespace

// X [M,K] fp16 (pre-rotation activations), signs [K/128,128] fp32, ang [K/128,448,2] fp32
// (cos, sin of theta), packed [K,N/2] uint8, scale [K,N/128] fp32. Returns [M,N] fp16 in the
// rotated output domain, i.e. w4a16_gemv_sm120(act_rotate_quant_sm120(X), packed, scale).
torch::Tensor w4a4_gemv_sm120(torch::Tensor X, torch::Tensor signs, torch::Tensor ang,
                              torch::Tensor B_packed, torch::Tensor scale, double clip, int64_t qmax) {
    TORCH_CHECK(X.is_cuda() && signs.is_cuda() && ang.is_cuda() && B_packed.is_cuda() && scale.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(X.is_contiguous() && B_packed.is_contiguous() && scale.is_contiguous(),
                "X, packed and scale must be contiguous");
    TORCH_CHECK(X.dim() == 2 && X.scalar_type() == at::kHalf, "X must be fp16 [M,K]");
    const int64_t M = X.size(0);
    const int64_t K = X.size(1);
    const int64_t N = B_packed.size(1) * 2;
    TORCH_CHECK(M >= 1 && M <= MAX_ROWS, "w4a4_gemv_sm120 handles M in [1,4]");
    TORCH_CHECK(K % BLK == 0, "K must be a multiple of 128");
    TORCH_CHECK(N % 128 == 0, "N must be a multiple of 128");
    TORCH_CHECK(B_packed.scalar_type() == at::kByte && B_packed.size(0) == K,
                "B_packed must be uint8 [K, N/2]");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.size(0) == K && scale.size(1) == N / 128,
                "scale must be fp32 [K, N/128]");
    TORCH_CHECK(signs.scalar_type() == at::kFloat && signs.is_contiguous() && signs.dim() == 2 &&
                    signs.size(0) == K / BLK && signs.size(1) == BLK,
                "signs must be contiguous fp32 [K/128,128]");
    TORCH_CHECK(ang.scalar_type() == at::kFloat && ang.is_contiguous() && ang.dim() == 3 &&
                    ang.size(0) == K / BLK && ang.size(1) == PAIRS && ang.size(2) == 2,
                "ang must be contiguous fp32 [K/128,448,2]");

    const int split_k = split_k_for((int)N, (int)K);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto scratch = torch::empty({(int64_t)split_k * M * N}, X.options().dtype(at::kFloat));
    auto Y = torch::empty({M, N}, X.options());
    float* Pp = scratch.data_ptr<float>();
    auto* Yp = reinterpret_cast<__half*>(Y.data_ptr<at::Half>());
    const auto* Xp = reinterpret_cast<const __half*>(X.data_ptr<at::Half>());
    const float* Sg = signs.data_ptr<float>();
    const auto* An = reinterpret_cast<const float2*>(ang.data_ptr<float>());
    const uint8_t* Bp = B_packed.data_ptr<uint8_t>();
    const float* Sp = scale.data_ptr<float>();

    dim3 grid((unsigned)((N + BN - 1) / BN), (unsigned)split_k);
#define LAUNCH_W4A4(MM)                                                                          \
    w4a4_gemv_kernel<MM><<<grid, THREADS, 0, stream>>>(                                          \
        Xp, Sg, An, Bp, Sp, Pp, (int)N, (int)K, split_k, (float)clip, (int)qmax)
    switch (M) {
        case 1: LAUNCH_W4A4(1); break;
        case 2: LAUNCH_W4A4(2); break;
        case 3: LAUNCH_W4A4(3); break;
        default: LAUNCH_W4A4(4); break;
    }
#undef LAUNCH_W4A4
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const long total = (long)M * N;
    const int red_blocks = (int)std::min<long>((total + RED_THREADS - 1) / RED_THREADS, 4096L);
    w4a4_reduce_kernel<<<red_blocks, RED_THREADS, 0, stream>>>(Pp, Yp, total, split_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a4_gemv_sm120", &w4a4_gemv_sm120,
          "W4A4 decode GEMV with the SureQuant activation transform folded in (M in [1,4])");
}
