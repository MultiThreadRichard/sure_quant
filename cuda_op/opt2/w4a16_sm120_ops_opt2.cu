// w4a16_sm120_ops.cu — SureQuant W4A16 operators specialised for the
// NVIDIA RTX 6000D (SM120 / Blackwell consumer die, GB202-class).
//
// This is a *new* operator set.  It does not replace cuda_op/w4a16_ops.cu and
// shares no code with it; the two are drop-in interchangeable because the
// compute contract and the weight layout are identical.
//
// Design rationale and the hardware measurements behind every constant below
// are recorded in cuda_op/w4a16_sm120_kernel_design.md.
//
// ---------------------------------------------------------------------------
// Compute contract (identical to w4a16_ops.cu)
// ---------------------------------------------------------------------------
//     z[m,n] = sum_k  A[m,k] * ( code[k,n] * scale[k, n>>7] )
//
//   A        [M,K]      fp16, activations
//   code     signed two's-complement int4, 2 values packed per uint8
//            (low nibble = even n, high nibble = odd n), logical [K,N]
//   B_packed [K,N/2]    uint8
//   scale    [K,N/128]  fp32, per_vector_block granularity -> k-dependent
//   z        [M,N]      fp16, pre-rotation output
//
// ---------------------------------------------------------------------------
// Why this file exists: the SM89 operator is latency-bound, not BW-bound
// ---------------------------------------------------------------------------
// Measured on the RTX 6000D, cuda_op/w4a16_ops.cu sits at a *flat* 0.242 ms
// for every M from 8 to 512 -- the same time as for M=1 -- while cuBLAS fp16
// needs 0.017 ms at M=8.  That is a 15x loss, and it is structural rather than
// tuning: the kernel has an effective pipeline depth of one K-tile, so a
// K=4096 reduction is 128 back-to-back DRAM round trips.
//
// The three structural fixes here:
//
//  1. A real STAGES-deep cp.async pipeline.  Each stage is its own cp.async
//     group, retired with cp.async.wait_group<STAGES-2>, so STAGES-1 K-tiles
//     are in flight at all times.
//
//  2. An M-adaptive block tile plus split-K.  With BM=128 the grid for M<=128
//     is just N/128 = 32 blocks, i.e. 32 of the machine's 156 SMs are alive,
//     and a BM=128 tile with M=16 throws away 8/9 of the tensor-core work.
//     BM tracks M, and K is split until the grid can cover the machine.
//
//  3. A LUT-based int4 -> fp16 dequantisation whose output feeds ldmatrix
//     directly, so the inner loop is plain `ldmatrix` + `mma.sync` with no
//     repacking pass and no per-k scale load in the critical path.
//
// Deliberate non-choices, for the record:
//   * wgmma / tcgen05 / TMA are not used.  tcgen05 and wgmma are rejected by
//     ptxas for sm_120; TMA is accepted but buys nothing here because the
//     weight stream is only 0.5 bytes/element and already coalesced.
//   * int4/int8 tensor cores are not used for the mainloop.  The s4
//     m16n8k64 path measures only 263 TFLOP/s on this part (1.8x fp16, not
//     4x), and `scale` is k-dependent so the dequantised product
//     x[k]*code[k,n]*scale[k,n>>7] cannot be factorised into an integer
//     mainloop anyway.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

// BN is fixed at 128 because that is exactly the width of one `scale` block:
// a block tile therefore needs a single scale column index, and a thread's
// 8 packed columns always live inside one block.
#define SM120_BN 128
// Shared-memory row padding, in halfs.  Chosen so the 8 row addresses an
// ldmatrix touches land in 8 distinct shared-memory banks:
//   A: (32+8)*2 = 80 B = 20 words -> banks 0,20,8,28,16,4,24,12
//   B: (128+8)*2 = 272 B = 68 words -> banks 0,4,8,...,28
// Both strides stay 16-byte aligned, which cp.async requires.
#define SM120_PAD_A 8
#define SM120_PAD_B 8

// K-granularity the public entry point validates against, overridable at build
// time (see W4A16_SM120_TUNE in w4a16_sm120_ops.py).  32 is the loosest K this
// kernel family can tile; the per-shape tile table below picks the actual K-tile
// depth, up to 64 when K permits.  Pipeline depth is a property of the tile
// table, not a global knob: it is bounded by shared memory.
#ifndef SM120_BK
#define SM120_BK 32
#endif

// ===========================================================================
// PTX helpers
// ===========================================================================

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_src));
}
// .cg only accepts size 16; the 4-byte scale copy uses .ca.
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

// A 16x16 fp16 tile, row-major in shared memory with row stride `ld`.
// ldmatrix.x4 returns the four 8x8 sub-matrices in *natural* order, which is
// exactly the order mma.m16n8k16 wants (verified by dumping the registers --
// see the design note; the "swap r1/r2" folklore applies to ldmatrix.x4 used
// with a different smem layout, not this one):
//   matrix 0 (rows 0-7,  k 0-7 ) -> a0
//   matrix 1 (rows 8-15, k 0-7 ) -> a1
//   matrix 2 (rows 0-7,  k 8-15) -> a2
//   matrix 3 (rows 8-15, k 8-15) -> a3
__device__ __forceinline__ void ldsm_a_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                          uint32_t& a3, const __half* base, int ld,
                                          int lane) {
    const int mat = lane >> 3;           // 0..3
    const int row = lane & 7;            // 0..7
    const int rm = (mat & 1) * 8 + row;  // matrices 1,3 are the lower 8 rows
    const int ck = (mat >> 1) * 8;       // matrices 2,3 are k+8
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(base + rm * ld + ck);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

// B tile stored row-major as [k][n].  .trans delivers exactly the
// mma.m16n8k16 B fragment:
//   b0 = {B[2t][g],   B[2t+1][g]}
//   b1 = {B[2t+8][g], B[2t+9][g]}      with t = lane&3, g = lane>>2
// Lanes 0-7 address rows k..k+7, lanes 8-15 address rows k+8..k+15.
__device__ __forceinline__ void ldsm_b_x2_trans(uint32_t& b0, uint32_t& b1,
                                                const __half* row0, int ld, int lane) {
    // Each of the 16 addressing lanes supplies one *row* of the 8x8 matrix, so
    // the address must vary with lane&7: lane j (0..7) -> row j, lane 8+j ->
    // row j+8.  Dropping the `lane&7` term makes all 8 rows of a matrix load
    // from the same smem row, which silently collapses the whole k-group of 8
    // onto one weight row (b0 = {B[k0][g], B[k0][g]}).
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

// ===========================================================================
// 256-entry int4 -> fp16 pair lookup table, built once per block.
// ===========================================================================
// The alternative (shift/mask/sign-extend/convert per value) costs ~5
// instructions per 2 weights; the table costs one LDS.32.  Both sit far below
// the tensor-core issue budget, but the table also keeps the dequant loop
// short enough to unroll cleanly inside the pipeline.
// NB: strided, not `if (tid < 256)` -- the 128-thread BM=16 configuration
// would otherwise leave half the table uninitialised.
__device__ __forceinline__ void build_int4_pair_lut(__half2* lut, int tid, int nthr) {
#pragma unroll
    for (int i = tid; i < 256; i += nthr) {
        const int lo = i & 0x0F;
        const int hi = (i >> 4) & 0x0F;
        const int slo = (lo < 8) ? lo : lo - 16;   // two's-complement int4
        const int shi = (hi < 8) ? hi : hi - 16;
        lut[i] = __halves2half2(__float2half((float)slo), __float2half((float)shi));
    }
}

// ===========================================================================
// GEMM kernel
// ===========================================================================
// Block tile BM x 128 x BK.  NWARP_M x NWARP_N warps, each owning
// NFRAG_M x NFRAG_N m16n8k16 accumulator fragments.
template <int BM, int BK, int STAGES, int NWARP_M, int NWARP_N, int NFRAG_M,
          int NFRAG_N>
struct GConfig {
    static constexpr int NTHREADS = NWARP_M * NWARP_N * 32;
    static constexpr int WTM = NFRAG_M * 16;   // warp tile rows
    static constexpr int WTN = NFRAG_N * 8;    // warp tile cols
    static constexpr int LDA = BK + SM120_PAD_A;
    static constexpr int LDB = SM120_BN + SM120_PAD_B;
    static constexpr int A_STAGE = BM * LDA;                  // halfs
    static constexpr int BP_STAGE = BK * (SM120_BN / 2);      // bytes
    static constexpr int B_STAGE = BK * LDB;                  // halfs
    static constexpr int EPI = NWARP_M * NWARP_N * 256 * 4;   // bytes
    static constexpr int NKSTEP = BK / 16;
    // One stage's worth of the `scale` column this block multiplies by.  A
    // block owns exactly one scale block (BN == 128), so it needs
    // scale[k][sblock] for the BK rows of the tile: BK floats, staged once per
    // stage instead of re-fetched per output element.
    static constexpr int SC_STAGE = BK;   // floats
    static_assert(BM == NWARP_M * WTM, "BM != NWARP_M * NFRAG_M * 16");
    static_assert(SM120_BN == NWARP_N * WTN, "128 != NWARP_N * NFRAG_N * 8");
    static_assert(BK % 16 == 0, "BK must be a multiple of 16");
    static constexpr int SMEM_BYTES =
        STAGES * (A_STAGE * 2 + BP_STAGE + B_STAGE * 2 + SC_STAGE * 4) + EPI;
};

template <int BM, int BK, int STAGES, int NWARP_M, int NWARP_N, int NFRAG_M,
          int NFRAG_N>
__global__ void __launch_bounds__(
    GConfig<BM, BK, STAGES, NWARP_M, NWARP_N, NFRAG_M, NFRAG_N>::NTHREADS)
w4a16_gemm_sm120_kernel(const __half* __restrict__ A,
                        const uint8_t* __restrict__ B_packed,
                        const float* __restrict__ scale,
                        __half* __restrict__ C,
                        float* __restrict__ partial,
                        int M, int N, int K, int split_k) {
    using G = GConfig<BM, BK, STAGES, NWARP_M, NWARP_N, NFRAG_M, NFRAG_N>;

    // blockIdx.z selects the split-K slice, exactly as the host-side
    // split_k_range() would: slice z owns K-tiles [z*base + min(z,rem), ...).
    // Computing it here rather than on the host keeps the whole grid -- all
    // slices -- inside a single launch.  (Issuing one launch per slice while
    // still passing the full split_k-deep grid.z runs split_k * split_k*
    // blocks and redoes every slice split_k times.)
    const int split_idx = blockIdx.z;
    const int split_tiles = K / BK;
    const int split_base = split_tiles / split_k;
    const int split_rem = split_tiles % split_k;
    const int k_begin = (split_idx * split_base +
                         (split_idx < split_rem ? split_idx : split_rem)) * BK;
    const int k_len = (split_base + (split_idx < split_rem ? 1 : 0)) * BK;

    extern __shared__ char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    uint8_t* Bsp = reinterpret_cast<uint8_t*>(As + (size_t)STAGES * G::A_STAGE);
    __half* Bs = reinterpret_cast<__half*>(Bsp + (size_t)STAGES * G::BP_STAGE);
    float* epi = reinterpret_cast<float*>(Bs + (size_t)STAGES * G::B_STAGE);
    float* scs = epi + (size_t)NWARP_M * NWARP_N * 256;

    __shared__ __half2 s_lut[256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / NWARP_N;
    const int wn = warp % NWARP_N;

    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * SM120_BN;
    const int sblock = n0 >> 7;   // BN == 128 == one scale block

    build_int4_pair_lut(s_lut, tid, G::NTHREADS);

    float acc[NFRAG_M][NFRAG_N][4];
#pragma unroll
    for (int i = 0; i < NFRAG_M; ++i)
#pragma unroll
        for (int j = 0; j < NFRAG_N; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    // k_len is a whole number of BK tiles, and the split_k chunks partition
    // [0,K) exactly, so no per-element K range check is needed anywhere.
    const int ntiles = k_len / BK;

    auto issue_tile = [&](int st, int tit) {
        const int gkbase = k_begin + tit * BK;
        // ---- A: 16-byte chunks, zero-filled past the end of the M range ----
        constexpr int ACH = BK / 8;
#pragma unroll
        for (int c = tid; c < BM * ACH; c += G::NTHREADS) {
            const int r = c / ACH;
            const int cc = c % ACH;
            const int gm = m0 + r;
            __half* dst = As + (size_t)st * G::A_STAGE + r * G::LDA + cc * 8;
            if (gm < M) {
                cp_async16(dst, A + (size_t)gm * K + gkbase + cc * 8);
            } else {
                __half2* d2 = reinterpret_cast<__half2*>(dst);
                d2[0] = __float2half2_rn(0.f);
                d2[1] = __float2half2_rn(0.f);
                d2[2] = __float2half2_rn(0.f);
                d2[3] = __float2half2_rn(0.f);
            }
        }
        // ---- B: packed int4, 16-byte chunks (4 per 64-byte row) ----
        constexpr int BCH = (SM120_BN / 2) / 16;
#pragma unroll
        for (int c = tid; c < BK * BCH; c += G::NTHREADS) {
            const int r = c / BCH;
            const int cc = c % BCH;
            cp_async16(Bsp + (size_t)st * G::BP_STAGE + r * (SM120_BN / 2) + cc * 16,
                       B_packed + (size_t)(gkbase + r) * (N / 2) + (n0 >> 1) + cc * 16);
        }
        // ---- scale column: BK floats, one per tile row, in the same commit group ----
        float* sc = scs + (size_t)st * G::SC_STAGE;
        for (int r = tid; r < BK; r += G::NTHREADS)
            cp_async4(sc + r, scale + (size_t)(gkbase + r) * (N >> 7) + sblock);
    };

    // Unpack one K-tile of weights into fp16 with the scale folded in.  The
    // nibble order matches the layout: low nibble -> even column.
    auto dequant_tile = [&](int st, int tit) {
        constexpr int NB = BK * (SM120_BN / 2);
        constexpr int PER = NB / G::NTHREADS;
        static_assert(NB % G::NTHREADS == 0, "B tile must divide NTHREADS");
        __half* bs = Bs + (size_t)st * G::B_STAGE;
        const uint8_t* bp = Bsp + (size_t)st * G::BP_STAGE;
        const float* sc = scs + (size_t)st * G::SC_STAGE;
#pragma unroll
        for (int t = 0; t < PER; ++t) {
            const int idx = tid + t * G::NTHREADS;
            const int r = idx / (SM120_BN / 2);
            const int n2 = idx % (SM120_BN / 2);
            const __half2 v = __hmul2(s_lut[bp[idx]], __half2half2(__float2half(sc[r])));
            *reinterpret_cast<__half2*>(bs + r * G::LDB + n2 * 2) = v;
        }
    };

    auto do_mma = [&](int st, int ks) {
        const int k0 = ks * 16;
        uint32_t af[NFRAG_M][4];
#pragma unroll
        for (int i = 0; i < NFRAG_M; ++i)
            ldsm_a_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                      As + (size_t)st * G::A_STAGE + (wm * G::WTM + i * 16) * G::LDA +
                          k0,
                      G::LDA, lane);
        uint32_t bf[NFRAG_N][2];
#pragma unroll
        for (int j = 0; j < NFRAG_N; ++j)
            ldsm_b_x2_trans(bf[j][0], bf[j][1],
                            Bs + (size_t)st * G::B_STAGE + k0 * G::LDB + wn * G::WTN +
                                j * 8,
                            G::LDB, lane);
#pragma unroll
        for (int i = 0; i < NFRAG_M; ++i)
#pragma unroll
            for (int j = 0; j < NFRAG_N; ++j) mma_f16_16x8x16(acc[i][j], af[i], bf[j]);
    };

    // ---- prologue: STAGES-1 tiles in flight ----
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < ntiles) issue_tile(s, s);
        cp_async_commit();   // commit even when empty, to keep group indices aligned
    }

    // ---- mainloop ----
    // Two barriers per tile.  The first also proves that every warp has finished
    // mma(kt-1), so slot (kt-1)%STAGES can be refilled before dequant runs.
    for (int kt = 0; kt < ntiles; ++kt) {
        const int cur = kt % STAGES;
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nxt = kt + STAGES - 1;
        if (nxt < ntiles) issue_tile(nxt % STAGES, nxt);
        cp_async_commit();
        dequant_tile(cur, kt);
        __syncthreads();   // Bs[cur] complete
#pragma unroll
        for (int ks = 0; ks < G::NKSTEP; ++ks) do_mma(cur, ks);
    }

    // ---- epilogue: stage each 16x8 fragment through shared memory ----
    float* ep = epi + (size_t)warp * 256;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool direct = (split_k == 1);

#pragma unroll
    for (int i = 0; i < NFRAG_M; ++i) {
#pragma unroll
        for (int j = 0; j < NFRAG_N; ++j) {
            const int cm = m0 + wm * G::WTM + i * 16;
            const int cn = n0 + wn * G::WTN + j * 8;
            ep[g * 8 + t * 2] = acc[i][j][0];
            ep[g * 8 + t * 2 + 1] = acc[i][j][1];
            ep[(g + 8) * 8 + t * 2] = acc[i][j][2];
            ep[(g + 8) * 8 + t * 2 + 1] = acc[i][j][3];
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 128; e += 32) {
                const int src = e + lane;
                const int gm = cm + (src >> 3);
                const int gn = cn + (src & 7);
                if (gm < M) {
                    if (direct)
                        C[(size_t)gm * N + gn] = __float2half(ep[src]);
                    else
                        partial[((size_t)split_idx * M + gm) * N + gn] = ep[src];
                }
            }
            __syncwarp();
        }
    }
}

// ===========================================================================
// Deterministic split-K reduction: one thread per output element, fixed order.
// ===========================================================================
__global__ void w4a16_split_k_reduce_kernel(const float* __restrict__ P,
                                            __half* __restrict__ C, long total,
                                            int split_k) {
    for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < split_k; ++s) a += P[(size_t)s * total + idx];
        C[idx] = __float2half(a);
    }
}

// ===========================================================================
// GEMV / small-M GEMM  (the "streaming" path, M <= 16)
// ===========================================================================
// Two regimes share this kernel because they have the same binding constraint.
// Decode (M <= 4) and the small-prefill band touch every weight byte once with
// almost no reuse, so the task is to pull the packed stream at DRAM rate; the
// tensor-core GEMM below stages B through shared memory twice (raw packed, then
// dequantised fp16) and, with only a handful of warps resident, never gets
// enough loads in flight to cover L2 latency.  Measured on the RTX 6000D at
// M=1/K=N=4096 the GEMM's cp.async path alone costs 34us of the 53us total,
// while this kernel moves the same bytes in 19us.
//
// Each thread owns COLS adjacent columns and walks a K range, keeping a COLS
// wide fp32 accumulator per input row.  The inner loop's only global traffic is
// the weight stream: one 32-bit load per 8 packed columns, with x[] and the
// scale column staged in shared memory.  Raising MAXM amortises the pack word
// and its nibble extraction over more rows, so COLS is traded down as MAXM
// grows to keep the accumulator tile in registers (MAXM*COLS <= 64).
#define GEMV_THREADS 256
#define GEMV_KTILE 256
#define GEMV_PF 16
// Loads per batch in the split-K reduction (both the fused tail and the
// standalone reducer this file still carries for A/B).  The batch groups loads
// only -- the sum stays strictly s-ascending either way, so every value here
// gives the same numbers.  Swept 8/16/32/64: 8 is best or level everywhere, 64
// loses up to 20% to register pressure.  The tail turns out not to be
// load-latency bound at all (widening 8->32 moved it <3%), so batch 8 -- the
// value the original reducer used -- stays.
#ifndef GEMV_RBATCH
#define GEMV_RBATCH 8
#endif
// 1 = the split-K reduction runs in the GEMV kernel's tail (one launch);
// 0 = it stays a second `w4a16_gemv_reduce_kernel` launch.  Only the launch
// structure changes -- both arms produce bit-identical output, which the bench
// asserts -- so flipping this isolates exactly what fusing the reducer buys.
//
// Default 0: the fused arm is correct and fully parallel, but still loses.
// Decode's second launch costs essentially nothing (see the report: the whole
// two-launch wall time sits within 0.25us of the sum of the two kernels'
// device times), while fusing has to publish `partial`, elect a reducer and
// wait for the tile -- a handoff the launch used to provide for free.  That
// handoff measures +0.6..1.4us of device time, so the fused decode path is
// slower than the one it replaces.  Kept compiled and bit-identical so the
// negative result stays reproducible.
#ifndef OPT2_FUSE_REDUCE
#define OPT2_FUSE_REDUCE 0
#endif
// Threads per CTA in the standalone split-K reducer.  With one element per
// thread the CTA count is fixed at total/threads, so a smaller block spreads the
// same element count over more SMs; the per-element sum is untouched, which
// keeps every value here bit-identical.  64 replaces `_opt`'s 256: at M=1 the
// reducer only had total/256 = 16 CTAs to work with, which cannot fill 156 SMs,
// and 64 threads doubles that to 32.  Swept 32/64/128/256 -- 64 is best or level
// on every decode shape, worth up to 0.71us (~6%) of end-to-end latency, and 32
// starts to lose on the widest shapes.
#ifndef GEMV_RED_THREADS
#define GEMV_RED_THREADS 64
#endif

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
w4a16_gemv_sm120_kernel(const __half* __restrict__ X,
                        const uint8_t* __restrict__ B_packed,
                        const float* __restrict__ scale,
                        float* __restrict__ partial,
                        __half* __restrict__ Y,
                        int* __restrict__ counter,
                        int M, int N, int K, int split_k, int red_cap) {
    static_assert(COLS == 4 || COLS == 8, "packed stream is read as uint32 = 8 nibbles");
    static_assert(MAXM * COLS <= 64, "accumulator tile must stay in registers");
    constexpr int BN = GEMV_THREADS * COLS;
    static_assert(BN % 128 == 0, "column tile must be scale-block aligned");
    // A column tile spans BN/128 `scale` blocks.  They all need staging: a
    // single per-k scalar would be shared by threads that belong to *different*
    // scale blocks, and the load loop would then race the BN/128 values against
    // each other (only correct when the whole tile sits in one 128-column
    // block, which is why N=128 looked fine while N>=256 did not).
    constexpr int SBLK = BN / 128;

    const int t = threadIdx.x;
    // Split-K slice: blockIdx.y owns the K range [split_idx*kper, ...) and the
    // matching `partial` slab.  It must come from blockIdx.y -- collapsing every
    // slice onto slab 0 leaves slabs 1..split_k-1 uninitialised and the reducer
    // sums them.
    const int split_idx = blockIdx.y;
    // A tail block may start beyond N; clamp rather than early-return, so that
    // every thread still reaches the block-wide barriers below.  N % 128 == 0
    // plus BN % 128 == 0 guarantees a clamped thread's COLS columns stay in
    // range and share one scale block.
    const int col = min(blockIdx.x * BN + t * COLS, N - COLS);
    const int sblock = col >> 7;   // constant across a thread's COLS columns
    const int nbyte = col >> 1;
    // Position of this thread's scale block *within the tile*, i.e. its slab of
    // s_sc.  Derived from the clamped `col` so a tail block's clamped threads
    // land on a slab that actually exists.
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
        // The first group of weight loads is issued before x and the scale column are
        // staged, so the two sets of global latency overlap.
        uint32_t pk[GEMV_PF], pn[GEMV_PF];
        gemv_load_group<COLS, GEMV_PF>(pk, bcol, N / 2, klen, 0);
#pragma unroll
        for (int m = 0; m < MAXM; ++m)
            for (int i = t; i < klen; i += GEMV_THREADS)
                s_x[m][i] = (m < M) ? X[(size_t)m * K + kt + i] : __float2half(0.f);
        // Slabs past the end of N belong to columns this block never writes;
        // zero them so the clamped threads read something defined.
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
        // No `m >= M` guard: s_x is zero-filled past the live rows, so dead rows add
        // fmaf(0, w, acc) == acc.  A runtime guard would stop nvcc unrolling the m loop.
        for (int i = 0; i < klen; i += GEMV_PF) {
            if (i + GEMV_PF < klen) gemv_load_group<COLS, GEMV_PF>(pn, bcol, N / 2, klen, i + GEMV_PF);
            gemv_consume_group<MAXM, COLS, GEMV_PF>(acc, pk, s_sc[sblk], s_x, i, klen);
#pragma unroll
            for (int u = 0; u < GEMV_PF; ++u) pk[u] = pn[u];
        }
    }

    // The whole thread is past the end of N; its clamped columns were already
    // written by the preceding thread.  It must still stay alive for the
    // reduction barrier below, so this is a guarded store rather than a return.
    const bool in_range = (blockIdx.x * BN + (t + 1) * COLS) <= N;
    if (in_range) {
        const int mlim = (M < MAXM) ? M : MAXM;
        float* out = partial + (size_t)split_idx * M * N;
        for (int m = 0; m < mlim; ++m)
#pragma unroll
            for (int c = 0; c < COLS; ++c) out[(size_t)m * N + col + c] = acc[m][c];
    }

#if !OPT2_FUSE_REDUCE
    (void)Y;
    (void)counter;
    (void)red_cap;
    return;   // reduction stays a separate kernel; see w4a16_gemv_reduce_kernel
#endif
    // --- fused split-K reduction: rank-elected reducers, per-tile barrier ----
    // This is `w4a16_gemv_reduce_kernel`'s body moved in-kernel so decode costs
    // one launch instead of two.
    //
    // Why the election is per *column tile*.  A reducer's output chunk -- 256
    // consecutive columns of one row, one element per thread -- is fed by every
    // split-K slice, i.e. by every CTA of that column tile.  So a reducer is
    // only sound once all gridDim.y CTAs of its own tile have published, and its
    // tile is the *only* thing it has to wait for.  Two earlier elections got
    // this wrong and both are recorded in the report:
    //   * one global ticket, R reducers: rank r proves only r+1 CTAs arrived, so
    //     all but the true last read slabs whose writer has not fenced yet.
    //     R == 1 is the sole sound point and puts the whole reduction on a single
    //     CTA -- 5-10x slower, since the reduction is L2-bandwidth bound
    //     (~3.2 TB/s over 128 CTAs) and one CTA reaches ~46 GB/s.
    //   * one counter per chunk: sound, but the winner is "whoever arrives last
    //     on that counter", and a CTA's arrival is temporally clustered, so the
    //     same last-finishing CTA of a tile wins all of its chunks.  Measured
    //     4-11x slower: reducer parallelism collapses from total/256 to gridDim.x.
    //
    // So: elect by *rank* on one counter per tile, and let the elected reducers
    // wait for their own tile.  Rank gridDim.y-nred .. gridDim.y-1 become the
    // nred reducers; the rest retire immediately.  The waiting is bounded by the
    // tile's remaining CTAs, and it overlaps other tiles' GEMV work instead of
    // serialising behind the whole grid the way a second kernel launch does.
    //
    // Deadlock.  A spinning CTA never frees its SM slot, so a spin is only safe
    // if the spinners can never fill the machine.  Total spinners is
    // at most gridDim.x*nred, and red_cap is chosen on the host so that
    // gridDim.x*nred < (blocks resident across the device, from
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor).  With that strict bound at
    // least one slot is always free, so every CTA is eventually scheduled, every
    // tile counter reaches gridDim.y, and every spin terminates.  nred is also
    // capped at gridDim.y so the ranks stay one-to-one with reducers.
    __threadfence();   // publish `partial` before any ticket can elect a reducer
    __syncthreads();

    constexpr int SUB = BN / GEMV_THREADS;   // chunks per row per column tile
    const int chunks_per_tile = M * SUB;     // M*SUB <= MAXM*SUB <= 32 < GEMV_THREADS
    __shared__ int s_rank;
    if (t == 0) s_rank = atomicAdd(&counter[blockIdx.x], 1);
    __syncthreads();

    int nred = chunks_per_tile;
    const int per_tile = red_cap / (int)gridDim.x;
    if (nred > (int)gridDim.y) nred = (int)gridDim.y;
    if (nred > per_tile) nred = per_tile;
    if (nred < 1) nred = 1;

    const int rid = s_rank - ((int)gridDim.y - nred);
    if (rid < 0) return;   // thread-uniform: s_rank is shared

    if (t == 0) {          // wait for this tile's own writers, nobody else's
        volatile int* arrival = &counter[blockIdx.x];
        while (*arrival < (int)gridDim.y) { }
    }
    __syncthreads();
    __threadfence();       // acquire: the producers' fences now cover our loads

    const long total = (long)M * N;
    for (int i = rid; i < chunks_per_tile; i += nred) {
        const int m = i / SUB;
        const int col = blockIdx.x * BN + (i % SUB) * GEMV_THREADS + t;
        if (col >= N) continue;              // tail tile: past the live columns
        const size_t idx = (size_t)m * N + col;

        float a = 0.0f;
        int s = 0;
        // The batch exists only to overlap L2 latency: loads are issued
        // GEMV_RBATCH at a time, but the additions still run strictly
        // s-ascending.  That order is what keeps this bit-identical to the
        // standalone reducer (which batched 8).  A short final batch clamps its
        // address into range and drops the duplicate loads from the sum.
        //
        // __ldcg, not a plain load: there is no kernel boundary here to
        // invalidate this CTA's L1, and the slab was written by another CTA.
        // Bypassing L1 costs nothing (the data is an L2 hit either way) and
        // removes the only stale-read path in the fusion.
        for (; s + GEMV_RBATCH <= split_k; s += GEMV_RBATCH) {
            float p[GEMV_RBATCH];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                p[u] = __ldcg(&partial[(size_t)(s + u) * total + idx]);
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u) a += p[u];
        }
        if (s < split_k) {
            float p[GEMV_RBATCH];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                p[u] = __ldcg(&partial[(size_t)min(s + u, split_k - 1) * total + idx]);
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                if (s + u < split_k) a += p[u];
        }
        Y[idx] = __float2half(a);
    }
}

// ===========================================================================
// Standalone split-K reducer -- the "before" arm of the fusion
// ===========================================================================
// Kept so OPT2_FUSE_REDUCE=0 builds the pre-fusion two-launch decode path out
// of the same source, which is what makes the fusion A/B in the bench honest
// (same compiler, same flags, same everything else).  Only the load batching
// differs from `_opt`: the original hard-coded 8, this one takes GEMV_RBATCH.
__global__ void w4a16_gemv_reduce_kernel(const float* __restrict__ P,
                                         __half* __restrict__ Y, long total,
                                         int split_k) {
    for (long idx = blockIdx.x * (long)blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        float a = 0.0f;
        int s = 0;
        for (; s + GEMV_RBATCH <= split_k; s += GEMV_RBATCH) {
            float p[GEMV_RBATCH];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                p[u] = P[(size_t)(s + u) * total + idx];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u) a += p[u];
        }
        if (s < split_k) {
            float p[GEMV_RBATCH];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                p[u] = P[(size_t)min(s + u, split_k - 1) * total + idx];
#pragma unroll
            for (int u = 0; u < GEMV_RBATCH; ++u)
                if (s + u < split_k) a += p[u];
        }
        Y[idx] = __float2half(a);
    }
}

// ===========================================================================
// Host side
// ===========================================================================
namespace {

constexpr int kBK = SM120_BK;   // every GEMM instantiation uses the same BK

struct GemmArgs {
    int M, K, N;
};

GemmArgs check_gemm_args(const torch::Tensor& A, const torch::Tensor& B_packed,
                         const torch::Tensor& scale) {
    TORCH_CHECK(A.is_cuda() && B_packed.is_cuda() && scale.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(A.is_contiguous() && B_packed.is_contiguous() && scale.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B_packed.dim() == 2 && scale.dim() == 2,
                "A, B_packed and scale must be 2-D");
    TORCH_CHECK(A.scalar_type() == at::kHalf, "A must be fp16");
    TORCH_CHECK(B_packed.scalar_type() == at::kByte, "B_packed must be uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale must be fp32");

    GemmArgs a;
    a.M = (int)A.size(0);
    a.K = (int)A.size(1);
    a.N = (int)B_packed.size(1) * 2;
    TORCH_CHECK(B_packed.size(0) == a.K, "B_packed must be [K, N/2]");
    TORCH_CHECK(scale.size(0) == a.K && scale.size(1) == a.N / 128,
                "scale must be [K, N/128]");
    TORCH_CHECK(a.N % SM120_BN == 0, "N must be a multiple of 128");
    TORCH_CHECK(a.K % kBK == 0, "K must be a multiple of 32");
    return a;
}

// BM tracks M so tensor-core work is not discarded, and K is split until the
// grid can cover the machine's 156 SMs.
struct TileChoice {
    int bm;
    int split_k;
};

TileChoice choose_tile(int M, int N, int K) {
    // M <= kStreamMaxM never reaches here: those shapes go to the streaming
    // kernel, which does not stage the weights through shared memory at all and
    // measured ~1.5-2.2x faster (see the design note).
    int bm = 128;
    if (M <= 16) bm = 16;
    else if (M <= 32) bm = 32;
    else if (M <= 64) bm = 64;

    const int nb = ((M + bm - 1) / bm) * (N / SM120_BN);
    // Conservative: K/64 is the tile count of the *narrowest* tile the table
    // can pick, so the guard holds for the BK=32 fallback too.
    const int ntiles = K / 64;
    int sk = 1;
    if (nb < 156) {
        sk = (156 + nb - 1) / nb;
        sk = std::min(sk, std::max(1, ntiles / 4));   // >= 4 K-tiles per block
    }
    return {bm, sk};
}

// The split-K chunking that used to live here is now done in the kernel from
// blockIdx.z -- see w4a16_gemm_sm120_kernel.  Keeping it on the host meant one
// launch per slice, and because each launch still carried the full split_k-deep
// grid.z, every slice was computed split_k times.

int reduce_blocks(long total, int threads) {
    return (int)std::min<long>((total + threads - 1) / threads, 4096L);
}

}  // namespace

namespace {
// Defined below with the GEMV entry point; the GEMM routes small M to it.
torch::Tensor stream_gemm(const __half* Xp, const uint8_t* Bp, const float* Sp, int M,
                          int K, int N, const torch::TensorOptions& opts,
                          cudaStream_t stream);
// Where the streaming kernel stops winning.  Measured at K=N=4096 on the RTX
// 6000D (us): M=1 24 vs 53, M=4 28 vs 53, M=8 35 vs 53 -- streaming; M=16 91 vs
// 53 -- tensor core.  The crossover is sharp because MAXM*COLS is bounded at 64
// accumulator registers, so M=16 has to drop to 4 columns per thread and the
// per-packed-word instruction cost doubles while the FMA cover per x-load
// halves.
constexpr int kStreamMaxM = 8;
}  // namespace

// ---------------------------------------------------------------------------
// w4a16_gemm_sm120
// ---------------------------------------------------------------------------
torch::Tensor w4a16_gemm_sm120(torch::Tensor A, torch::Tensor B_packed,
                               torch::Tensor scale) {
    const GemmArgs a = check_gemm_args(A, B_packed, scale);
    const int M = a.M, K = a.K, N = a.N;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const auto* Ap = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const auto* Bp = B_packed.data_ptr<uint8_t>();
    const auto* Sp = scale.data_ptr<float>();

    // Decode and the small-prefill band are weight-streaming problems, not
    // tensor-core problems: at M <= 16 there is not enough reuse to pay for
    // staging B twice (packed, then fp16) through shared memory, and the
    // tensor-core path measures ~2.5x slower there.  Same numerics, different
    // dataflow.
    if (M <= kStreamMaxM) {
        return stream_gemm(Ap, Bp, Sp, M, K, N, A.options(), stream);
    }

    auto C = torch::empty({M, N}, A.options());
    auto* Cp = reinterpret_cast<__half*>(C.data_ptr<at::Half>());

    const TileChoice tc = choose_tile(M, N, K);
    const int split_k = tc.split_k;

    torch::Tensor scratch;
    float* Pp = nullptr;
    if (split_k > 1) {
        scratch = torch::empty({(long)split_k * M * N}, A.options().dtype(at::kFloat));
        Pp = scratch.data_ptr<float>();
    }

#define LAUNCH_GEMM(TBM, TBK, TST, WM_, WN_, FM, FN)                                   \
    do {                                                                               \
        using G = GConfig<TBM, TBK, TST, WM_, WN_, FM, FN>;                            \
        static bool attr_done = false;                                                 \
        if (!attr_done) {                                                              \
            const cudaError_t e = cudaFuncSetAttribute(                                \
                w4a16_gemm_sm120_kernel<TBM, TBK, TST, WM_, WN_, FM, FN>,              \
                cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM_BYTES);           \
            /* Silently ignoring this is how an over-sized tile surfaces as a bare  \
               "invalid argument" at the launch site instead of naming the config.  */ \
            TORCH_CHECK(e == cudaSuccess, "sm120 GEMM BM=", TBM,                            \
                        " needs ", G::SMEM_BYTES, " B smem: ",                         \
                        cudaGetErrorString(e));                                        \
            attr_done = true;                                                          \
        }                                                                              \
        /* grid.z is the split-K axis: one launch covers every slice. */             \
        dim3 grid((M + TBM - 1) / TBM, N / SM120_BN, split_k);                         \
        w4a16_gemm_sm120_kernel<TBM, TBK, TST, WM_, WN_, FM, FN>                       \
            <<<grid, G::NTHREADS, G::SMEM_BYTES, stream>>>(Ap, Bp, Sp, Cp, Pp, M, N,   \
                                                           K, split_k);                \
    } while (0)

    // Tile table.  Each row is (BM, BK, stages, warp grid, fragments-per-warp).
    // BK=64 halves the number of pipeline rounds and doubles the bytes per
    // cp.async round, which measured 27% faster at BM=16; it needs K to be a
    // multiple of 64, so rows fall back to BK=32 otherwise.
    //
    // Stages is not a free knob: this part's dynamic shared-memory ceiling is
    // sharedMemPerBlockOptin = 101376 B, minus the 2 KiB static s_lut.  Each row
    // below is the deepest pipeline that fits; go deeper and
    // cudaFuncSetAttribute rejects it, which the launch site now reports by
    // name.  Budgets, as SMEM_BYTES + 2048:
    //   BK=64: BM=16 4*24064+ 4096 = 100352   BM=32 3*26368+ 8192 =  87296
    //          BM=64 2*30976+ 8192 =  70144   BM=128 2*40192+16384 =  96768
    //   BK=32: BM=16 4*12160+ 4096 =  52736   BM=32 4*13440+ 8192 =  61952
    //          BM=64 4*16000+ 8192 =  72192   BM=128 4*21120+16384 = 100864
    const bool k64 = (K % 64 == 0);
    if (tc.bm == 16) {
        if (k64) LAUNCH_GEMM(16, 64, 4, 1, 4, 1, 4);
        else LAUNCH_GEMM(16, 32, 4, 1, 4, 1, 4);
    } else if (tc.bm == 32) {
        if (k64) LAUNCH_GEMM(32, 64, 3, 2, 4, 1, 4);
        else LAUNCH_GEMM(32, 32, 4, 2, 4, 1, 4);
    } else if (tc.bm == 64) {
        if (k64) LAUNCH_GEMM(64, 64, 2, 4, 2, 1, 8);
        else LAUNCH_GEMM(64, 32, 4, 4, 2, 1, 8);
    } else {
        if (k64) LAUNCH_GEMM(128, 64, 2, 4, 2, 2, 8);
        else LAUNCH_GEMM(128, 32, 4, 4, 2, 2, 8);
    }
#undef LAUNCH_GEMM
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (split_k > 1) {
        const long total = (long)M * N;
        const int threads = 256;
        w4a16_split_k_reduce_kernel<<<reduce_blocks(total, threads), threads, 0,
                                      stream>>>(Pp, Cp, total, split_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return C;
}

// ---------------------------------------------------------------------------
// Streaming path: the GEMV kernel used as a small-M GEMM
// ---------------------------------------------------------------------------
namespace {

// Split K until enough blocks exist to fill all 156 SMs; unlike the GEMM this
// does not duplicate weight traffic, each slice owns a disjoint K range.
//
// The floor on K-per-slice matters as much as the ceiling.  A column tile is
// GEMV_THREADS*8 wide, so a narrow N yields very few of them: N=4096 gives two,
// and filling 156 SMs then needs 78 K-slices.  Capping at K/128 instead stops
// at 32 and leaves two thirds of the machine idle -- measured 23.2us on
// (K,N)=(4096,4096) against 16.2us for the v1 kernel it is meant to replace.
// K/64 admits the 78-way split while still giving every block a few KB of work.
int stream_split_k(int N, int K, int cols) {
    const int nblocks_n = std::max(1, N / (GEMV_THREADS * cols));
    int split_k = 1;
    if (nblocks_n < 156) {
        split_k = (156 + nblocks_n - 1) / nblocks_n;
        split_k = std::min(split_k, std::max(1, K / 64));
    }
    return split_k;
}

// Upper bound on how many CTAs of `w4a16_gemv_sm120_kernel` can be resident at
// once, i.e. the number of CTAs the scheduler can hold at the same time.  The
// in-kernel reduction's spin is only deadlock-free while the spinning CTAs
// cannot fill this, so the kernel is told the bound rather than assuming one.
// Cached: the occupancy query is a driver call and the answer is fixed for a
// given instantiation, device and GEMV_THREADS.
template <int MAXM, int COLS>
int stream_red_cap() {
    static int cap = -1;
    if (cap < 0) {
        int per_sm = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, w4a16_gemv_sm120_kernel<MAXM, COLS>, GEMV_THREADS, 0) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            per_sm = 1;
        }
        if (per_sm < 1) per_sm = 1;
        int sms = 0;
        (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        if (sms < 1) sms = 1;
        cap = per_sm * sms;
    }
    return cap;
}

// Shapes are validated by the caller; M must be in [1, kStreamMaxM].
torch::Tensor stream_gemm(const __half* Xp, const uint8_t* Bp, const float* Sp, int M,
                          int K, int N, const torch::TensorOptions& opts,
                          cudaStream_t stream) {
    // The split is computed for 8 columns per thread so the summation order is
    // unchanged; the 4-column tiling only doubles the CTA count.
    const int split_k = stream_split_k(N, K, 8);
    const int bn = GEMV_THREADS * 4;

    const long total = (long)M * N;
    dim3 grid((N + bn - 1) / bn, split_k);

    // In fused mode the arrival counters ride in the tail of the partial buffer
    // rather than in a tensor of their own: decode is close to host-bound at
    // these shapes, so dropping an ATen allocation is worth more than the tidier
    // separate tensor would be.  There is exactly one counter per column tile --
    // a CTA only ever waits on the CTAs that share its tile, so nothing finer is
    // needed.  They cannot be left dirty for the next call: the counter is both
    // "has everyone arrived" and "am I late enough to be a reducer", so a stale
    // value would silently mis-elect.  `torch::empty` may hand back memory that
    // was never zeroed, hence the memset -- one small memset on the copy engine,
    // measured cheap next to the launch it removes -- but "cheap" was not
    // "free", and this memset's ~1.65us of wall gap is one of the reasons the
    // fused arm loses; see w4a16_sm120_splitk_reduce_optimization.md.
    const int ncounters = (int)grid.x;
    auto scratch = torch::empty({(long)split_k * M * N + OPT2_FUSE_REDUCE * ncounters},
                                opts.dtype(at::kFloat));
    auto Y = torch::empty({M, N}, opts);
    float* Pp = scratch.data_ptr<float>();
    auto* Yp = reinterpret_cast<__half*>(Y.data_ptr<at::Half>());
    auto* Cp = reinterpret_cast<int*>(Pp + (size_t)split_k * M * N);
#if OPT2_FUSE_REDUCE
    C10_CUDA_CHECK(cudaMemsetAsync(Cp, 0, (size_t)ncounters * sizeof(int), stream));
#endif

    // grid.y carries the split-K slice index; the kernel reads it as blockIdx.y
    // so that each slice fills its own `partial` slab.  The residency bound is
    // only meaningful to the fused tail, so the unfused build skips the query.
#if OPT2_FUSE_REDUCE
#define STREAM_RED_CAP(MM, CC) stream_red_cap<MM, CC>()
#else
#define STREAM_RED_CAP(MM, CC) 0
#endif
#define LAUNCH_STREAM(MM, CC)                                                     \
    w4a16_gemv_sm120_kernel<MM, CC><<<grid, GEMV_THREADS, 0, stream>>>(           \
        Xp, Bp, Sp, Pp, Yp, Cp, M, N, K, split_k, STREAM_RED_CAP(MM, CC))
    switch (M) {
        case 1: LAUNCH_STREAM(1, 4); break;
        case 2: LAUNCH_STREAM(2, 4); break;
        case 3: LAUNCH_STREAM(3, 4); break;
        case 4: LAUNCH_STREAM(4, 4); break;
        default: LAUNCH_STREAM(8, 4); break;   // M in [5, kStreamMaxM]
    }
#undef LAUNCH_STREAM
    C10_CUDA_KERNEL_LAUNCH_CHECK();

#if !OPT2_FUSE_REDUCE
    const int threads = GEMV_RED_THREADS;
    w4a16_gemv_reduce_kernel<<<reduce_blocks(total, threads), threads, 0, stream>>>(
        Pp, Yp, total, split_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return Y;
}

}  // namespace

// ---------------------------------------------------------------------------
// w4a16_gemv_sm120
// ---------------------------------------------------------------------------
torch::Tensor w4a16_gemv_sm120(torch::Tensor X, torch::Tensor B_packed,
                               torch::Tensor scale) {
    TORCH_CHECK(X.is_cuda() && B_packed.is_cuda() && scale.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(X.is_contiguous() && B_packed.is_contiguous() && scale.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(X.dim() == 2 && X.scalar_type() == at::kHalf, "X must be fp16 [M,K]");
    TORCH_CHECK(B_packed.scalar_type() == at::kByte, "B_packed must be uint8");
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale must be fp32");

    const int M = (int)X.size(0);
    const int K = (int)X.size(1);
    const int N = (int)B_packed.size(1) * 2;
    TORCH_CHECK(M >= 1 && M <= 4, "w4a16_gemv_sm120 handles M in [1,4]");
    TORCH_CHECK(B_packed.size(0) == K, "B_packed must be [K, N/2]");
    TORCH_CHECK(scale.size(0) == K && scale.size(1) == N / 128,
                "scale must be [K, N/128]");
    TORCH_CHECK(N % SM120_BN == 0, "N must be a multiple of 128");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    return stream_gemm(reinterpret_cast<const __half*>(X.data_ptr<at::Half>()),
                       B_packed.data_ptr<uint8_t>(), scale.data_ptr<float>(), M, K, N,
                       X.options(), stream);
}

// ---------------------------------------------------------------------------
// inverse rotation epilogue:  y = R^{-1} z  (Givens^{-1} then Hadamard^{-1})
// ---------------------------------------------------------------------------
// R is block-diagonal: every 128 consecutive output columns share one (theta,
// signs) pair, and the transform is applied to each row independently.
//
// Why v1 (cuda_op/w4a16_ops.cu) is slow here, measured on this part:
//   * one 128-element transform per *block of 128 threads*, in shared memory;
//   * a __syncthreads() after every one of the 14 butterfly stages -> 14
//     barriers per 128 elements, with only 64 of the 128 threads doing the
//     Givens half of them;
//   * every stage re-reads and re-writes the whole 128-element vector through
//     shared memory, so each element makes 28 shared-memory round trips;
//   * theta is reloaded from L2 once per *row*.
// It moves 33.5 MB at (M,N)=(4096,4096) in 0.236 ms -- 285 GB/s, 20.6x slower
// than a plain device copy and 8.4x off the 1341 GB/s roofline for that
// traffic.  It is issue/latency bound, not bandwidth bound, so the same
// traffic could be moved in ~25 us.
//
// This version puts one row in one warp's registers and replaces shared memory
// with register moves and warp shuffles:
//
//     lane l holds columns { l, l+32, l+64, l+96 }   ->   float v[0..3]
//
// That layout is chosen so the two widest stages of *both* transforms (stride
// 32 and 64) stay inside a lane -- for a column c = l + 32r, flipping bit 5 or
// bit 6 only changes r -- leaving just the five narrowest stages (stride 16, 8,
// 4, 2, 1) to a __shfl_xor_sync.  Consequences: no barrier anywhere in the
// butterfly, one register-resident pass over the data instead of 28 shared
// round trips, and 1/32 as many angle fetches (one warp-wide load covers 32
// lanes instead of one thread).
//
// Both transforms reduce to the same per-element update.  Writing the pair
// (me, other) with the other element at column (col ^ 2^L):
//     Givens, stage L, angles c = cos(theta), s = -sin(theta):
//         x[me] = c * x[me] + sign * s * x[other]
//     Hadamard, stage h (no angles):
//         x[me] = x[me] + sign * x[other]
// with sign = -1 when bit L of `col` is clear and +1 when it is set (Hadamard
// carries the -1 on the *other* term instead, which is the same thing after the
// sign is folded into x[other]).
//
// The angle that drives a Givens pair is indexed by the pair id
// j = ((col >> (L+1)) << L) | (col & (2^L - 1)), which is the same for both
// elements of the pair: adding 2^L to a column whose bit L is clear cannot
// carry into bit L+1, so the high bits are untouched and the low L bits are
// untouched.  For L <= 4 and col = lane + 32r this collapses to
// j = (r << 4) | jlow(lane, L), and the four angles a lane needs land in four
// distinct banks 128 B apart, i.e. one conflict-free warp-wide float2 load per
// stage.

// (WARPS, RPT) = (8, 8), i.e. 256 threads and 64 rows per block.  The sweep is
// flat -- (4,8) and (8,8) split 6-6 across twelve shapes from (1,4096) to
// (4096,11008) and differ by 0.7% on the sum -- so this is a tie-break, not a
// win: (8,8) was kept because it is faster in the M ~ 256..576 band (7-8%,
// which is LLaVA-1.5-7B's 576-token prefill) and in the M <= 8 decode band,
// which are the shapes this op actually runs at.  Both are tunable at build
// time via W4A16_SM120_TUNE, see w4a16_sm120_ops.py.
#ifndef IROT_WARPS
#define IROT_WARPS 8      // warps per block
#endif
#ifndef IROT_RPT
#define IROT_RPT 8        // rows per warp; see the sincos budget note
#endif

// Pair id of the Givens angle for the element in column `col` at stage L.
template <int L>
__device__ __forceinline__ int givens_j(int col) {
    constexpr int STRIDE = 1 << L;
    return ((col >> (L + 1)) << L) | (col & (STRIDE - 1));
}

// One Givens stage, applied in place to the four elements a lane owns.
template <int L>
__device__ __forceinline__ void givens_step(float (&v)[4],
                                            const float2* __restrict__ ang, int lane) {
    constexpr int STRIDE = 1 << L;
    float xo[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        xo[r] = (STRIDE >= 32) ? v[r ^ (STRIDE >> 5)]      // bit 5/6 of col == a bit of r
                               : __shfl_xor_sync(0xffffffffu, v[r], STRIDE);
    // Both halves of the pair read the *old* values, so the fetch above has to
    // complete for all four registers before any of them is overwritten.
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = lane + 32 * r;
        const float2 a = ang[L * 64 + givens_j<L>(col)];
        const float s = (col & STRIDE) ? a.y : -a.y;       // -theta on the bit-clear side
        v[r] = fmaf(s, xo[r], a.x * v[r]);
    }
}

// One Hadamard (FWHT) stage, stride h.  No angles: the pair transform is (a+b,
// a-b), and the sign splits the two: bit set takes b - a, bit clear takes a + b.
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

// R^{-1} on one 128-wide block, entirely in registers.
__device__ __forceinline__ void rotate128_inverse(float (&v)[4],
                                                  const float2* __restrict__ ang, int lane) {
    // Givens^{-1}: full butterfly, stride 64 -> 1, angle -theta.
    givens_step<6>(v, ang, lane);
    givens_step<5>(v, ang, lane);
    givens_step<4>(v, ang, lane);
    givens_step<3>(v, ang, lane);
    givens_step<2>(v, ang, lane);
    givens_step<1>(v, ang, lane);
    givens_step<0>(v, ang, lane);
    // Hadamard^{-1}: FWHT, stride 1 -> 64 (unnormalised; the 1/sqrt(128) and the
    // signs are folded into s_sign at staging time).
    fwht_step<1>(v, lane);
    fwht_step<2>(v, lane);
    fwht_step<4>(v, lane);
    fwht_step<8>(v, lane);
    fwht_step<16>(v, lane);
    fwht_step<32>(v, lane);
    fwht_step<64>(v, lane);
}

// One warp per row, `WARPS` rows per block per pass, `RPT` passes.
template <int WARPS, int RPT>
__global__ void __launch_bounds__(WARPS * 32)
inverse_rotate_sm120_kernel(const __half* __restrict__ z, __half* __restrict__ y,
                            int M, int N, const float* __restrict__ signs,
                            const float* __restrict__ theta, const __half* __restrict__ bias) {
    constexpr int NTHREADS = WARPS * 32;
    __shared__ float2 s_ang[448];    // (cos(theta), -sin(theta)) for this 128-block
    __shared__ float s_sign[128];    // hadamard signs, pre-scaled by 1/sqrt(128)

    const int b = blockIdx.y;
    const int tid = threadIdx.x;

    // The trig is folded into the kernel rather than left to the caller.  The v1
    // python wrapper launches two elementwise kernels for theta.cos() and
    // theta.sin(); measured on this part those cost 13.9 us at *any* M, which is
    // more than the whole M=1 decode GEMM (14.1 us) and 1.4x the v1 M=1 epilogue
    // it feeds.
    //
    // It is a per-block cost, so it has to be amortised over rows: 448 sincos
    // spread over 32*WARPS lanes is ~1.75 iterations each for ~70 cycles of
    // work, against 224 butterfly ops per thread per row.  At RPT=1 that would
    // be a 31% surcharge and at (M,N)=(4096,4096) it would be recomputed 512x
    // per column group for 14336 distinct angles.  RPT rows per warp divides it:
    // ~2.5/(WARPS*RPT) of the block's work, i.e. 7.8% here.
    for (int i = tid; i < 448; i += NTHREADS) {
        float sn, cs;
        sincosf(-theta[(size_t)b * 448 + i], &sn, &cs);
        s_ang[i] = make_float2(cs, sn);
    }
    for (int i = tid; i < 128; i += NTHREADS)
        s_sign[i] = signs[(size_t)b * 128 + i] * 0.08838834764831845f;
    __syncthreads();     // the only barrier in this kernel

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_base = blockIdx.x * (WARPS * RPT);

#pragma unroll
    for (int t = 0; t < RPT; ++t) {
        const int m = m_base + t * WARPS + warp;
        if (m >= M) break;   // uniform across the warp, and the barrier is behind us
        const size_t row = (size_t)m * N + (size_t)b * 128 + lane;

        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = __half2float(__ldg(&z[row + 32 * r]));

        rotate128_inverse(v, s_ang, lane);

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float out = v[r] * s_sign[lane + 32 * r];
            if (bias != nullptr) out += __half2float(__ldg(&bias[(size_t)b * 128 + lane + 32 * r]));
            y[row + 32 * r] = __float2half(out);
        }
    }
}

torch::Tensor inverse_rotate_sm120(torch::Tensor z, torch::Tensor signs, torch::Tensor theta,
                                   torch::Tensor bias) {
    TORCH_CHECK(z.is_cuda() && signs.is_cuda() && theta.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(z.is_contiguous() && signs.is_contiguous() && theta.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(z.dim() == 2 && z.scalar_type() == at::kHalf, "z must be fp16 [M,N]");
    TORCH_CHECK(signs.scalar_type() == at::kFloat && theta.scalar_type() == at::kFloat,
                "signs and theta must be fp32");

    const int M = (int)z.size(0);
    const int N = (int)z.size(1);
    TORCH_CHECK(N % 128 == 0, "N must be a multiple of 128");
    const int nb = N / 128;
    TORCH_CHECK(signs.size(0) == nb && signs.size(1) == 128, "signs must be [N/128, 128]");
    TORCH_CHECK(theta.size(0) == nb && theta.size(1) == 448, "theta must be [N/128, 448]");
    const bool has_bias = bias.numel() != 0;
    if (has_bias) {
        TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.scalar_type() == at::kHalf &&
                        bias.numel() == N, "bias must be contiguous fp16 [N] on CUDA, or empty");
    }

    auto y = torch::empty({M, N}, z.options());
    if (M == 0) return y;

    // Column group on y so that consecutive blocks share the same theta slice in
    // L2; rows on x, which is the axis that varies in size.
    constexpr int RB = IROT_WARPS * IROT_RPT;   // rows per block
    dim3 grid((M + RB - 1) / RB, nb);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inverse_rotate_sm120_kernel<IROT_WARPS, IROT_RPT><<<grid, IROT_WARPS * 32, 0, stream>>>(
        reinterpret_cast<const __half*>(z.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), M, N,
        signs.data_ptr<float>(), theta.data_ptr<float>(),
        has_bias ? reinterpret_cast<const __half*>(bias.data_ptr<at::Half>()) : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// ---------------------------------------------------------------------------
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a16_gemm_sm120", &w4a16_gemm_sm120,
          "SM120 int4 x fp16 dequant GEMM (deep cp.async pipeline, M-adaptive "
          "tile, split-K)");
    m.def("w4a16_gemv_sm120", &w4a16_gemv_sm120,
          "SM120 int4 x fp16 GEMV for decode (M <= 4)");
    m.def("inverse_rotate_sm120", &inverse_rotate_sm120,
          "SM120 inverse-rotation epilogue (Givens^-1 then Hadamard^-1), "
          "warp-per-row register/shuffle butterfly with the trig fused in; "
          "optional fused bias (empty tensor = none)");
}
