// w4a16_sm120_fused.cu -- W4A16 GEMM with the inverse-rotation epilogue fused in,
// for the RTX 6000D (sm_120).
//
// Standalone: does not modify w4a16_sm120_ops.cu.  The mainloop, streaming GEMV and
// rotation helpers are copied here so the fused path builds as its own extension.
//
// Fusion strategy
//   split_k == 1  (large M, tile covers the grid): the BN=128 accumulator tile is
//                 exactly one rotation block.  It is rounded to fp16 into shared
//                 memory (reusing the pipeline buffers), each warp rotates whole rows
//                 in registers and writes y directly.  z never touches global memory.
//   split_k  > 1  (small M / occupancy-limited): the GEMM or GEMV writes fp32 partial
//                 slabs, and one reduce kernel sums them in fixed order, rounds to
//                 fp16 and rotates in the same pass.  This replaces the unfused
//                 reduce + rotate pair.
// z is rounded to fp16 before rotation in both paths, exactly as the unfused pipeline
// stores it, so results are comparable bit-for-bit with w4a16_gemm_sm120 followed by
// inverse_rotate_sm120.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

#define SM120_BN 128
#define SM120_PAD_A 8
#define SM120_PAD_B 8
#define SM120_LZ (SM120_BN + 8)   // fp16 row stride of the epilogue tile

// ===========================================================================
// PTX helpers
// ===========================================================================
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(saddr), "l"(gmem_src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm_a_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                          uint32_t& a3, const __half* base, int ld,
                                          int lane) {
    const int mat = lane >> 3;
    const int row = lane & 7;
    const int rm = (mat & 1) * 8 + row;
    const int ck = (mat >> 1) * 8;
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(base + rm * ld + ck);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_b_x2_trans(uint32_t& b0, uint32_t& b1,
                                                const __half* row0, int ld, int lane) {
    const int kk = (lane >> 3) & 1;
    const int row = kk * 8 + (lane & 7);
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(row0 + row * ld);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_f16_16x8x16(float* d, const uint32_t* a,
                                                const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void build_int4_pair_lut(__half2* lut, int tid, int nthr) {
#pragma unroll
    for (int i = tid; i < 256; i += nthr) {
        const int lo = i & 0x0F;
        const int hi = (i >> 4) & 0x0F;
        const int slo = (lo < 8) ? lo : lo - 16;
        const int shi = (hi < 8) ? hi : hi - 16;
        lut[i] = __halves2half2(__float2half((float)slo), __float2half((float)shi));
    }
}

// ===========================================================================
// Inverse rotation, register/shuffle butterfly (same arithmetic as the unfused op)
// ===========================================================================
template <int L>
__device__ __forceinline__ int givens_j(int col) {
    constexpr int STRIDE = 1 << L;
    return ((col >> (L + 1)) << L) | (col & (STRIDE - 1));
}

template <int L>
__device__ __forceinline__ void givens_step(float (&v)[4],
                                            const float2* __restrict__ ang, int lane) {
    constexpr int STRIDE = 1 << L;
    float xo[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        xo[r] = (STRIDE >= 32) ? v[r ^ (STRIDE >> 5)]
                               : __shfl_xor_sync(0xffffffffu, v[r], STRIDE);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        const float2 a = ang[L * 64 + givens_j<L>(col)];
        const float s = (col & STRIDE) ? a.y : -a.y;
        v[r] = fmaf(s, xo[r], a.x * v[r]);
    }
}

template <int H>
__device__ __forceinline__ void fwht_step(float (&v)[4], int lane) {
    float xo[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        xo[r] = (H >= 32) ? v[r ^ (H >> 5)]
                          : __shfl_xor_sync(0xffffffffu, v[r], H);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        v[r] = (col & H) ? (xo[r] - v[r]) : (v[r] + xo[r]);
    }
}

__device__ __forceinline__ void rotate128_inverse(float (&v)[4],
                                                  const float2* __restrict__ ang, int lane) {
    givens_step<6>(v, ang, lane);
    givens_step<5>(v, ang, lane);
    givens_step<4>(v, ang, lane);
    givens_step<3>(v, ang, lane);
    givens_step<2>(v, ang, lane);
    givens_step<1>(v, ang, lane);
    givens_step<0>(v, ang, lane);
    fwht_step<1>(v, lane);
    fwht_step<2>(v, lane);
    fwht_step<4>(v, lane);
    fwht_step<8>(v, lane);
    fwht_step<16>(v, lane);
    fwht_step<32>(v, lane);
    fwht_step<64>(v, lane);
}

// Per-block rotation tables: (cos, -sin) of the Givens angles and the pre-scaled
// Hadamard signs.  Computed exactly as the unfused kernel does, so results agree.
__device__ __forceinline__ void stage_rotation_tables(float2* s_ang, float* s_sign,
                                                      const float* __restrict__ signs,
                                                      const float* __restrict__ theta,
                                                      int b, int tid, int nthr) {
    for (int i = tid; i < 448; i += nthr) {
        float sn, cs;
        sincosf(-theta[(size_t)b * 448 + i], &sn, &cs);
        s_ang[i] = make_float2(cs, sn);
    }
    for (int i = tid; i < 128; i += nthr)
        s_sign[i] = signs[(size_t)b * 128 + i] * 0.08838834764831845f;
}

// ===========================================================================
// Shared GEMM mainloop: cp.async STAGES-deep pipeline, LUT dequant, ldmatrix + mma.
// Accumulates the BM x 128 tile for K tiles [k_begin, k_begin + ntiles*BK).
// ===========================================================================
template <int BM, int BK, int ST, int NWM, int NWN, int FM, int FN>
struct FusedCfg {
    static constexpr int NT = NWM * NWN * 32;
    static constexpr int LDA = BK + SM120_PAD_A;
    static constexpr int LDB = SM120_BN + SM120_PAD_B;
    static constexpr int A_STAGE = BM * LDA;               // halfs
    static constexpr int BP_STAGE = BK * (SM120_BN / 2);   // bytes
    static constexpr int B_STAGE = BK * LDB;               // halfs
    static constexpr int SC_STAGE = BK;                    // floats
    static constexpr int PIPE_BYTES =
        ST * (A_STAGE * 2 + BP_STAGE + B_STAGE * 2 + SC_STAGE * 4);
    static constexpr int EPI_BYTES = BM * SM120_LZ * 2;
    static constexpr int DYN_BYTES = PIPE_BYTES > EPI_BYTES ? PIPE_BYTES : EPI_BYTES;
    static_assert(BM == NWM * FM * 16, "BM != NWM * FM * 16");
    static_assert(SM120_BN == NWN * FN * 8, "128 != NWN * FN * 8");
    static_assert(BK % 16 == 0, "BK must be a multiple of 16");
    static_assert((BK * (SM120_BN / 2)) % NT == 0, "B tile must divide the block");
};

template <int BM, int BK, int ST, int NWM, int NWN, int FM, int FN>
__device__ __forceinline__ void gemm_mainloop(
    const __half* __restrict__ A, const uint8_t* __restrict__ Bq,
    const float* __restrict__ scale, int M, int N, int K, int m0, int n0, int k_begin,
    int ntiles, __half* As, uint8_t* Bsp, __half* Bs, float* scs,
    const __half2* s_lut, float (&acc)[FM][FN][4]) {
    using G = FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>;
    constexpr int NT = G::NT;
    constexpr int WTM = FM * 16;
    constexpr int WTN = FN * 8;
    constexpr int NKSTEP = BK / 16;
    constexpr int ACH = BK / 8;
    constexpr int BCH = (SM120_BN / 2) / 16;
    constexpr int NB = BK * (SM120_BN / 2);
    constexpr int PER = NB / NT;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWN;
    const int wn = warp % NWN;
    const int sblock = n0 >> 7;

    auto issue_tile = [&](int st, int tit) {
        const int gkbase = k_begin + tit * BK;
        for (int c = tid; c < BM * ACH; c += NT) {
            const int r = c / ACH;
            const int cc = c % ACH;
            const int gm = m0 + r;
            __half* dst = As + (size_t)st * G::A_STAGE + r * G::LDA + cc * 8;
            if (gm < M) {
                cp_async16(dst, A + (size_t)gm * K + gkbase + cc * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int c = tid; c < BK * BCH; c += NT) {
            const int r = c / BCH;
            const int cc = c % BCH;
            cp_async16(Bsp + (size_t)st * G::BP_STAGE + r * (SM120_BN / 2) + cc * 16,
                       Bq + (size_t)(gkbase + r) * (N / 2) + (n0 >> 1) + cc * 16);
        }
        float* sc = scs + (size_t)st * G::SC_STAGE;
        for (int r = tid; r < BK; r += NT)
            cp_async4(sc + r, scale + (size_t)(gkbase + r) * (N >> 7) + sblock);
    };

    auto dequant_tile = [&](int st) {
        __half* bs = Bs + (size_t)st * G::B_STAGE;
        const uint8_t* bp = Bsp + (size_t)st * G::BP_STAGE;
        const float* sc = scs + (size_t)st * G::SC_STAGE;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            const int idx = tid + t * NT;
            const int r = idx / (SM120_BN / 2);
            const int n2 = idx % (SM120_BN / 2);
            const __half2 v = __hmul2(s_lut[bp[idx]], __half2half2(__float2half(sc[r])));
            *reinterpret_cast<__half2*>(bs + r * G::LDB + n2 * 2) = v;
        }
    };

    auto do_mma = [&](int st, int ks) {
        const int k0 = ks * 16;
        uint32_t af[FM][4];
#pragma unroll
        for (int i = 0; i < FM; ++i)
            ldsm_a_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                      As + (size_t)st * G::A_STAGE + (wm * WTM + i * 16) * G::LDA + k0,
                      G::LDA, lane);
        uint32_t bf[FN][2];
#pragma unroll
        for (int j = 0; j < FN; ++j)
            ldsm_b_x2_trans(bf[j][0], bf[j][1],
                            Bs + (size_t)st * G::B_STAGE + k0 * G::LDB + wn * WTN + j * 8,
                            G::LDB, lane);
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) mma_f16_16x8x16(acc[i][j], af[i], bf[j]);
    };

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ntiles) issue_tile(s, s);
        cp_async_commit();
    }

    // Two barriers per tile.  The first also proves that every warp has finished
    // mma(kt-1), so slot (kt-1)%ST can be refilled before dequant runs.  The caller
    // must barrier again before reusing the pipeline buffers.
    for (int kt = 0; kt < ntiles; ++kt) {
        const int cur = kt % ST;
        cp_async_wait<ST - 2>();
        __syncthreads();
        const int nxt = kt + ST - 1;
        if (nxt < ntiles) issue_tile(nxt % ST, nxt);
        cp_async_commit();
        dequant_tile(cur);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < NKSTEP; ++ks) do_mma(cur, ks);
    }
}

// K range owned by split slice `split_idx` (partition of whole BK tiles).
__device__ __forceinline__ void split_range(int split_idx, int split_k, int K, int BK,
                                            int& k_begin, int& ntiles) {
    const int tiles = K / BK;
    const int base = tiles / split_k;
    const int rem = tiles % split_k;
    k_begin = (split_idx * base + (split_idx < rem ? split_idx : rem)) * BK;
    ntiles = base + (split_idx < rem ? 1 : 0);
}

// ===========================================================================
// Fused GEMM + inverse rotation (split_k == 1).  Grid: (M-tiles, N/128).
// ===========================================================================
template <int BM, int BK, int ST, int NWM, int NWN, int FM, int FN>
__global__ void __launch_bounds__(FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>::NT)
gemm_rot_fused_kernel(const __half* __restrict__ A, const uint8_t* __restrict__ Bq,
                      const float* __restrict__ scale, const float* __restrict__ signs,
                      const float* __restrict__ theta, __half* __restrict__ y, int M,
                      int N, int K) {
    using G = FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>;
    constexpr int NT = G::NT;
    constexpr int WTM = FM * 16;
    constexpr int WTN = FN * 8;

    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    uint8_t* Bsp = reinterpret_cast<uint8_t*>(As + (size_t)ST * G::A_STAGE);
    __half* Bs = reinterpret_cast<__half*>(Bsp + (size_t)ST * G::BP_STAGE);
    float* scs = reinterpret_cast<float*>(Bs + (size_t)ST * G::B_STAGE);

    __shared__ __half2 s_lut[256];
    __shared__ float2 s_ang[448];
    __shared__ float s_sign[128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWN;
    const int wn = warp % NWN;
    const int m0 = blockIdx.x * BM;
    const int b = blockIdx.y;
    const int n0 = b * SM120_BN;

    build_int4_pair_lut(s_lut, tid, NT);
    stage_rotation_tables(s_ang, s_sign, signs, theta, b, tid, NT);

    float acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    gemm_mainloop<BM, BK, ST, NWM, NWN, FM, FN>(A, Bq, scale, M, N, K, m0, n0, 0, K / BK,
                                                As, Bsp, Bs, scs, s_lut, acc);

    // The fp16 accumulator tile reuses the pipeline buffers, so every warp must be done
    // with its last mma first.
    __syncthreads();
    __half* zt = reinterpret_cast<__half*>(smem_raw);
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int row = wm * WTM + i * 16 + g;
            const int col = wn * WTN + j * 8 + t * 2;
            *reinterpret_cast<__half2*>(zt + row * SM120_LZ + col) =
                __floats2half2_rn(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<__half2*>(zt + (row + 8) * SM120_LZ + col) =
                __floats2half2_rn(acc[i][j][2], acc[i][j][3]);
        }
    __syncthreads();

    constexpr int NWARP = NWM * NWN;
    for (int row = warp; row < BM; row += NWARP) {
        const int gm = m0 + row;
        if (gm >= M) continue;   // warp-uniform: no lane reaches the shuffles below
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            v[r] = __half2float(zt[row * SM120_LZ + lane + 32 * r]);
        rotate128_inverse(v, s_ang, lane);
        __half* yr = y + (size_t)gm * N + n0 + lane;
#pragma unroll
        for (int r = 0; r < 4; ++r) yr[32 * r] = __float2half(v[r] * s_sign[lane + 32 * r]);
    }
}

// ===========================================================================
// Split-K partial GEMM (split_k > 1).  Grid: (M-tiles, N/128, split_k).
// Writes fp32 slabs partial[split][M][N]; the reduce kernel finishes the job.
// ===========================================================================
template <int BM, int BK, int ST, int NWM, int NWN, int FM, int FN>
__global__ void __launch_bounds__(FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>::NT)
gemm_partial_kernel(const __half* __restrict__ A, const uint8_t* __restrict__ Bq,
                    const float* __restrict__ scale, float* __restrict__ P, int M, int N,
                    int K, int split_k) {
    using G = FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>;
    constexpr int NT = G::NT;
    constexpr int WTM = FM * 16;
    constexpr int WTN = FN * 8;

    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    uint8_t* Bsp = reinterpret_cast<uint8_t*>(As + (size_t)ST * G::A_STAGE);
    __half* Bs = reinterpret_cast<__half*>(Bsp + (size_t)ST * G::BP_STAGE);
    float* scs = reinterpret_cast<float*>(Bs + (size_t)ST * G::B_STAGE);

    __shared__ __half2 s_lut[256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWN;
    const int wn = warp % NWN;
    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * SM120_BN;
    const int split_idx = blockIdx.z;

    int k_begin, ntiles;
    split_range(split_idx, split_k, K, BK, k_begin, ntiles);

    build_int4_pair_lut(s_lut, tid, NT);

    float acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    gemm_mainloop<BM, BK, ST, NWM, NWN, FM, FN>(A, Bq, scale, M, N, K, m0, n0, k_begin,
                                                ntiles, As, Bsp, Bs, scs, s_lut, acc);

    float* out = P + (size_t)split_idx * M * N;
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int row = m0 + wm * WTM + i * 16 + g;
            const int col = n0 + wn * WTN + j * 8 + t * 2;
            if (row < M)
                *reinterpret_cast<float2*>(out + (size_t)row * N + col) =
                    make_float2(acc[i][j][0], acc[i][j][1]);
            if (row + 8 < M)
                *reinterpret_cast<float2*>(out + (size_t)(row + 8) * N + col) =
                    make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

// ===========================================================================
// Split-K reduce fused with the inverse rotation.  One warp per row, 128 columns
// per block column b = blockIdx.y.  Summation order and fp16 rounding match
// w4a16_split_k_reduce_kernel exactly, so the output equals reduce-then-rotate.
// ===========================================================================
template <int WARPS, int RPT>
__global__ void __launch_bounds__(WARPS * 32)
reduce_rot_kernel(const float* __restrict__ P, __half* __restrict__ y, int M, int N,
                  int split_k, const float* __restrict__ signs,
                  const float* __restrict__ theta) {
    __shared__ float2 s_ang[448];
    __shared__ float s_sign[128];
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    stage_rotation_tables(s_ang, s_sign, signs, theta, b, tid, WARPS * 32);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t total = (size_t)M * N;
    const int m_base = blockIdx.x * (WARPS * RPT);
#pragma unroll
    for (int t = 0; t < RPT; ++t) {
        const int m = m_base + t * WARPS + warp;
        if (m >= M) break;
        const size_t row = (size_t)m * N + (size_t)b * SM120_BN + lane;
        // Eight split slices are loaded (4 columns each) before their adds, which stay
        // in s order, so the sums match the serial reduction bit for bit.
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int s = 0;
        for (; s + 8 <= split_k; s += 8) {
            float p[8][4];
#pragma unroll
            for (int u = 0; u < 8; ++u)
#pragma unroll
                for (int r = 0; r < 4; ++r) p[u][r] = P[(size_t)(s + u) * total + row + 32 * r];
#pragma unroll
            for (int u = 0; u < 8; ++u)
#pragma unroll
                for (int r = 0; r < 4; ++r) a[r] += p[u][r];
        }
        for (; s < split_k; ++s)
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] += P[(size_t)s * total + row + 32 * r];
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = __half2float(__float2half(a[r]));
        rotate128_inverse(v, s_ang, lane);
#pragma unroll
        for (int r = 0; r < 4; ++r) y[row + 32 * r] = __float2half(v[r] * s_sign[lane + 32 * r]);
    }
}

// ===========================================================================
// Streaming GEMV for M <= 8 (split-K partials; the reduce+rotate kernel finishes).
// Same dataflow as w4a16_sm120_ops.cu: each thread owns COLS columns and streams the
// packed weights once, with x and scale staged in shared memory.
// ===========================================================================
#define GEMV_THREADS 256
#define GEMV_KTILE 256
#define GEMV_PF 16

template <int COLS>
__device__ __forceinline__ uint32_t gemv_load_packed(const uint8_t* bp) {
    return (COLS == 8) ? *reinterpret_cast<const uint32_t*>(bp)
                       : (uint32_t)*reinterpret_cast<const uint16_t*>(bp);
}

template <int MAXM, int COLS>
__device__ __forceinline__ void gemv_accumulate(float (&acc)[MAXM][COLS], uint32_t packed,
                                                float sc,
                                                const __half (&xs)[MAXM][GEMV_KTILE], int i) {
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

// Loads PF consecutive packed rows starting at i0.  Rows past klen repeat the last
// valid row so the loads stay in bounds; gemv_consume_group skips them.
template <int COLS, int PF>
__device__ __forceinline__ void gemv_load_group(uint32_t (&pk)[PF], const uint8_t* bcol,
                                                int rowbytes, int klen, int i0) {
#pragma unroll
    for (int u = 0; u < PF; ++u)
        pk[u] = gemv_load_packed<COLS>(bcol + (size_t)min(i0 + u, klen - 1) * rowbytes);
}

template <int MAXM, int COLS, int PF>
__device__ __forceinline__ void gemv_consume_group(float (&acc)[MAXM][COLS],
                                                   const uint32_t (&pk)[PF],
                                                   const float* sc,
                                                   const __half (&xs)[MAXM][GEMV_KTILE],
                                                   int i0, int klen) {
#pragma unroll
    for (int u = 0; u < PF; ++u)
        if (i0 + u < klen) gemv_accumulate<MAXM, COLS>(acc, pk[u], sc[i0 + u], xs, i0 + u);
}

template <int MAXM, int COLS>
__global__ void __launch_bounds__(GEMV_THREADS)
gemv_partial_kernel(const __half* __restrict__ X, const uint8_t* __restrict__ B_packed,
                    const float* __restrict__ scale, float* __restrict__ partial, int M,
                    int N, int K, int split_k) {
    static_assert(COLS == 4 || COLS == 8, "packed stream is read as uint32 = 8 nibbles");
    static_assert(MAXM * COLS <= 64, "accumulator tile must stay in registers");
    constexpr int BN = GEMV_THREADS * COLS;
    constexpr int SBLK = BN / 128;

    const int t = threadIdx.x;
    const int split_idx = blockIdx.y;
    const int col = min(blockIdx.x * BN + t * COLS, N - COLS);
    const int sblock = col >> 7;
    const int nbyte = col >> 1;
    const int blkbase = (blockIdx.x * BN) >> 7;
    const int sblk = sblock - blkbase;
    const int nb128 = N >> 7;

    const int kper = (K + split_k - 1) / split_k;
    const int kbegin = split_idx * kper;
    const int kend = min(kbegin + kper, K);

    __shared__ __half s_x[MAXM][GEMV_KTILE];
    __shared__ float s_sc[SBLK][GEMV_KTILE];

    float acc[MAXM][COLS];
#pragma unroll
    for (int m = 0; m < MAXM; ++m)
#pragma unroll
        for (int c = 0; c < COLS; ++c) acc[m][c] = 0.0f;

    for (int kt = kbegin; kt < kend; kt += GEMV_KTILE) {
        const int klen = min(GEMV_KTILE, kend - kt);
        const uint8_t* bcol = B_packed + (size_t)kt * (N / 2) + nbyte;
        __syncthreads();
        // Weight loads for the first group are issued before x and the scale column are
        // staged, so the two sets of global latency overlap.
        uint32_t pk[GEMV_PF], pn[GEMV_PF];
        gemv_load_group<COLS, GEMV_PF>(pk, bcol, N / 2, klen, 0);
#pragma unroll
        for (int m = 0; m < MAXM; ++m)
            for (int i = t; i < klen; i += GEMV_THREADS)
                s_x[m][i] = (m < M) ? X[(size_t)m * K + kt + i] : __float2half(0.f);
#pragma unroll
        for (int b = 0; b < SBLK; ++b) {
            const int gb = blkbase + b;
            const bool live = gb < nb128;
            for (int i = t; i < klen; i += GEMV_THREADS)
                s_sc[b][i] = live ? scale[(size_t)(kt + i) * nb128 + gb] : 0.0f;
        }
        __syncthreads();

        // Each group's loads are issued while the previous group is consumed.  Per
        // accumulator the FMAs still run in increasing i, so results are unchanged.
        for (int i = 0; i < klen; i += GEMV_PF) {
            if (i + GEMV_PF < klen) gemv_load_group<COLS, GEMV_PF>(pn, bcol, N / 2, klen, i + GEMV_PF);
            gemv_consume_group<MAXM, COLS, GEMV_PF>(acc, pk, s_sc[sblk], s_x, i, klen);
#pragma unroll
            for (int u = 0; u < GEMV_PF; ++u) pk[u] = pn[u];
        }
    }

    if (blockIdx.x * BN + (t + 1) * COLS > N) return;
    float* out = partial + (size_t)split_idx * M * N;
    const int mlim = (M < MAXM) ? M : MAXM;
    for (int m = 0; m < mlim; ++m)
#pragma unroll
        for (int c = 0; c < COLS; ++c) out[(size_t)m * N + col + c] = acc[m][c];
}

// ===========================================================================
// Host side
// ===========================================================================
namespace {

struct Cfg { int bm, bk, st, nwm, nwn, fm, fn; };

// Fused tile table, indexed by cfg-1 from Python (cfg=0 selects automatically).
// Every row satisfies BM = nwm*fm*16, 128 = nwn*fn*8 and fits the dynamic shared
// memory budget together with the 6 KB of static tables.
constexpr Cfg kCfgs[] = {
    {16, 64, 3, 1, 4, 1, 4},  // 0
    {16, 64, 3, 1, 2, 1, 8},  // 1
    {32, 64, 3, 2, 4, 1, 4},  // 2
    {32, 64, 2, 2, 2, 1, 8},  // 3
    {64, 64, 2, 4, 2, 1, 8},  // 4
    {64, 64, 2, 2, 4, 2, 4},  // 5
    {128, 64, 2, 4, 2, 2, 8}, // 6
    {128, 64, 2, 8, 2, 1, 8}, // 7
    {16, 32, 4, 1, 4, 1, 4},  // 8
    {32, 32, 4, 2, 4, 1, 4},  // 9
    {64, 32, 4, 4, 2, 1, 8},  // 10
    {128, 32, 4, 4, 2, 2, 8}, // 11
    {64, 32, 4, 2, 4, 2, 4},  // 12
};
constexpr int kNumCfgs = sizeof(kCfgs) / sizeof(kCfgs[0]);

constexpr int kStaticSmem = 256 * 4 + 448 * 8 + 128 * 4;   // s_lut + s_ang + s_sign
constexpr int kSmemLimit = 101376;

int stream_split_k(int N, int K, int cols) {
    const int nblocks_n = std::max(1, N / (GEMV_THREADS * cols));
    int split_k = 1;
    if (nblocks_n < 156) {
        split_k = (156 + nblocks_n - 1) / nblocks_n;
        split_k = std::min(split_k, std::max(1, K / 64));
    }
    return split_k;
}

int gemm_split_k(int bm, int N, int K, int bk, int M) {
    const int nb = ((M + bm - 1) / bm) * (N / SM120_BN);
    int sk = 1;
    if (nb < 156) {
        sk = (156 + nb - 1) / nb;
        sk = std::min(sk, std::max(1, (K / bk) / 4));   // >= 4 K-tiles per slice
    }
    return sk;
}

template <int BM, int BK, int ST, int NWM, int NWN, int FM, int FN>
void run_gemm_rot(const __half* A, const uint8_t* B, const float* S, const float* sg,
                  const float* th, __half* Y, float* P, int M, int N, int K, int split,
                  cudaStream_t st) {
    using G = FusedCfg<BM, BK, ST, NWM, NWN, FM, FN>;
    constexpr int NT = G::NT;
    constexpr int DYN = G::DYN_BYTES;
    static bool attr_done = false;
    if (!attr_done) {
        cudaError_t e1 = cudaFuncSetAttribute(
            gemm_rot_fused_kernel<BM, BK, ST, NWM, NWN, FM, FN>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
        cudaError_t e2 = cudaFuncSetAttribute(
            gemm_partial_kernel<BM, BK, ST, NWM, NWN, FM, FN>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
        TORCH_CHECK(e1 == cudaSuccess && e2 == cudaSuccess, "sm120 fused GEMM BM=", BM,
                    " BK=", BK, " needs ", DYN + kStaticSmem, " B smem: ",
                    cudaGetErrorString(e1 == cudaSuccess ? e2 : e1));
        attr_done = true;
    }
    if (split == 1) {
        dim3 grid((M + BM - 1) / BM, N / SM120_BN);
        gemm_rot_fused_kernel<BM, BK, ST, NWM, NWN, FM, FN><<<grid, NT, DYN, st>>>(
            A, B, S, sg, th, Y, M, N, K);
    } else {
        dim3 grid((M + BM - 1) / BM, N / SM120_BN, split);
        gemm_partial_kernel<BM, BK, ST, NWM, NWN, FM, FN><<<grid, NT, DYN, st>>>(
            A, B, S, P, M, N, K, split);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dim3 rg((M + 15) / 16, N / SM120_BN);
        reduce_rot_kernel<8, 2><<<rg, 256, 0, st>>>(P, Y, M, N, split, sg, th);
    }
}

#define CASE_GEMM(IDX, BM, BK, ST, NWM, NWN, FM, FN)                          \
    case IDX:                                                                 \
        run_gemm_rot<BM, BK, ST, NWM, NWN, FM, FN>(A, B, S, sg, th, Y, P, M, N, K, \
                                                   split, st);               \
        break;

void dispatch_gemm(int idx, const __half* A, const uint8_t* B, const float* S,
                   const float* sg, const float* th, __half* Y, float* P, int M, int N,
                   int K, int split, cudaStream_t st) {
    switch (idx) {
        CASE_GEMM(0, 16, 64, 3, 1, 4, 1, 4)
        CASE_GEMM(1, 16, 64, 3, 1, 2, 1, 8)
        CASE_GEMM(2, 32, 64, 3, 2, 4, 1, 4)
        CASE_GEMM(3, 32, 64, 2, 2, 2, 1, 8)
        CASE_GEMM(4, 64, 64, 2, 4, 2, 1, 8)
        CASE_GEMM(5, 64, 64, 2, 2, 4, 2, 4)
        CASE_GEMM(6, 128, 64, 2, 4, 2, 2, 8)
        CASE_GEMM(7, 128, 64, 2, 8, 2, 1, 8)
        CASE_GEMM(8, 16, 32, 4, 1, 4, 1, 4)
        CASE_GEMM(9, 32, 32, 4, 2, 4, 1, 4)
        CASE_GEMM(10, 64, 32, 4, 4, 2, 1, 8)
        CASE_GEMM(11, 128, 32, 4, 4, 2, 2, 8)
        CASE_GEMM(12, 64, 32, 4, 2, 4, 2, 4)
        default: TORCH_CHECK(false, "cfg out of range");
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// w4a16_gemm_rot_sm120:  y = R^{-1}( A @ W )   (drop-in for the unfused pair
// w4a16_gemm_sm120 followed by inverse_rotate_sm120)
//   cfg = 0 : automatic tile choice; cfg = i+1 : force kCfgs[i] (M > 8 only)
// ---------------------------------------------------------------------------
torch::Tensor w4a16_gemm_rot_sm120(torch::Tensor A, torch::Tensor B_packed,
                                   torch::Tensor scale, torch::Tensor signs,
                                   torch::Tensor theta, int64_t cfg) {
    TORCH_CHECK(A.is_cuda() && B_packed.is_cuda() && scale.is_cuda() && signs.is_cuda() &&
                    theta.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(A.is_contiguous() && B_packed.is_contiguous() && scale.is_contiguous() &&
                    signs.is_contiguous() && theta.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(A.dim() == 2 && A.scalar_type() == at::kHalf, "A must be fp16 [M,K]");
    TORCH_CHECK(B_packed.scalar_type() == at::kByte, "B_packed must be uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat && signs.scalar_type() == at::kFloat &&
                    theta.scalar_type() == at::kFloat,
                "scale, signs and theta must be fp32");

    const int M = (int)A.size(0);
    const int K = (int)A.size(1);
    const int N = (int)B_packed.size(1) * 2;
    const int nb = N / SM120_BN;
    TORCH_CHECK(B_packed.size(0) == K, "B_packed must be [K, N/2]");
    TORCH_CHECK(scale.size(0) == K && scale.size(1) == nb, "scale must be [K, N/128]");
    TORCH_CHECK(N % SM120_BN == 0, "N must be a multiple of 128");
    TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32");
    TORCH_CHECK(signs.size(0) == nb && signs.size(1) == 128, "signs must be [N/128, 128]");
    TORCH_CHECK(theta.size(0) == nb && theta.size(1) == 448, "theta must be [N/128, 448]");

    auto y = torch::empty({M, N}, A.options());
    if (M == 0) return y;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();

    const auto* Ap = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const auto* Bp = B_packed.data_ptr<uint8_t>();
    const auto* Sp = scale.data_ptr<float>();
    const auto* sg = signs.data_ptr<float>();
    const auto* th = theta.data_ptr<float>();
    auto* Yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

    if (M <= 8) {
        // The split is computed for 8 columns per thread so the summation order is
        // unchanged; the 4-column tiling only doubles the CTA count.
        const int split = stream_split_k(N, K, 8);
        const int bn = GEMV_THREADS * 4;
        auto scratch = torch::empty({(long)split * M * N}, A.options().dtype(at::kFloat));
        float* Pp = scratch.data_ptr<float>();
        dim3 grid((N + bn - 1) / bn, split);
#define LAUNCH_STREAM(MM)                                                              \
    gemv_partial_kernel<MM, 4><<<grid, GEMV_THREADS, 0, st>>>(Ap, Bp, Sp, Pp, M, N, K, \
                                                              split)
        switch (M) {
            case 1: LAUNCH_STREAM(1); break;
            case 2: LAUNCH_STREAM(2); break;
            case 3: LAUNCH_STREAM(3); break;
            case 4: LAUNCH_STREAM(4); break;
            default: LAUNCH_STREAM(8); break;
        }
#undef LAUNCH_STREAM
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        reduce_rot_kernel<8, 2><<<dim3((M + 15) / 16, nb), 256, 0, st>>>(Pp, Yp, M, N,
                                                                       split, sg, th);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y;
    }

    int idx;
    if (cfg == 0) {
        const bool k64 = (K % 64 == 0);
        if (M <= 16)      idx = 8;
        else if (M <= 32) idx = k64 ? 2 : 9;
        else if (M <= 64) idx = k64 ? 4 : 12;
        else              idx = k64 ? 6 : 11;
    } else {
        TORCH_CHECK(cfg >= 1 && cfg <= kNumCfgs, "cfg must be 0 or in [1, ", kNumCfgs, "]");
        idx = (int)cfg - 1;
    }
    const Cfg c = kCfgs[idx];
    TORCH_CHECK(K % c.bk == 0, "K must be a multiple of the config's BK=", c.bk);
    const int split = gemm_split_k(c.bm, N, K, c.bk, M);

    torch::Tensor scratch;
    float* Pp = nullptr;
    if (split > 1) {
        scratch = torch::empty({(long)split * M * N}, A.options().dtype(at::kFloat));
        Pp = scratch.data_ptr<float>();
    }
    dispatch_gemm(idx, Ap, Bp, Sp, sg, th, Yp, Pp, M, N, K, split, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a16_gemm_rot_sm120", &w4a16_gemm_rot_sm120,
          "SM120 int4 x fp16 GEMM with fused inverse-rotation epilogue",
          pybind11::arg("A"), pybind11::arg("B_packed"), pybind11::arg("scale"),
          pybind11::arg("signs"), pybind11::arg("theta"), pybind11::arg("cfg") = 0);
    m.def("num_fused_cfgs", []() { return kNumCfgs; });
}
