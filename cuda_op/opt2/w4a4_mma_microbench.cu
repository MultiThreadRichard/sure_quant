// w4a4_mma_microbench.cu -- standalone microbenchmark for the W4A4 kernel design.
//
// Measures:
//   1. m16n8k64 s4.s4.s32 fragment layout against a CPU reference (plus a negative control
//      with two A registers swapped, which must mismatch).
//   2. MMA throughput for s4 (m16n8k64), s8 (m16n8k32) and f16 (m16n8k16, f32 accumulate).
//   3. dp4a throughput.
//   4. DRAM read bandwidth for decode weight sizes, with a warm and an L2-flushed (cold) run.
//
// Prints one JSON object on stdout. Progress messages go to stderr.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n",                     \
                         cudaGetErrorString(err_), __FILE__, __LINE__);           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

constexpr int WARPS_PER_BLOCK = 8;
constexpr int THREADS = WARPS_PER_BLOCK * 32;
constexpr int REPS = 5;
constexpr size_t PEAK_BYTES = size_t(1) << 30;
constexpr size_t FLUSH_BYTES = size_t(512) << 20;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ------------------------------------------------------------------ 1. layout check

__device__ __forceinline__ uint32_t pack_a_reg(const int8_t* a, int row, int kbase) {
    uint32_t r = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) r |= (uint32_t)(a[row * 64 + kbase + j] & 0xF) << (4 * j);
    return r;
}

__device__ __forceinline__ uint32_t pack_b_reg(const int8_t* b, int kbase, int col) {
    uint32_t r = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) r |= (uint32_t)(b[(kbase + j) * 8 + col] & 0xF) << (4 * j);
    return r;
}

// One warp per 16x8x64 tile. CONTROL swaps a1 and a2, which must produce mismatches.
template <bool CONTROL>
__global__ void s4_layout_kernel(const int8_t* A, const int8_t* B, int32_t* D, int tiles) {
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (tile >= tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int8_t* a = A + (size_t)tile * 16 * 64;
    const int8_t* b = B + (size_t)tile * 64 * 8;
    const uint32_t a0 = pack_a_reg(a, g, 8 * t);
    uint32_t a1 = pack_a_reg(a, g + 8, 8 * t);
    uint32_t a2 = pack_a_reg(a, g, 32 + 8 * t);
    const uint32_t a3 = pack_a_reg(a, g + 8, 32 + 8 * t);
    const uint32_t b0 = pack_b_reg(b, 8 * t, g);
    const uint32_t b1 = pack_b_reg(b, 32 + 8 * t, g);
    if (CONTROL) {
        const uint32_t tmp = a1;
        a1 = a2;
        a2 = tmp;
    }
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    int32_t* d = D + (size_t)tile * 16 * 8;
    d[g * 8 + 2 * t] = c0;
    d[g * 8 + 2 * t + 1] = c1;
    d[(g + 8) * 8 + 2 * t] = c2;
    d[(g + 8) * 8 + 2 * t + 1] = c3;
}

struct LayoutResult {
    int tiles = 0;
    int mismatches = 0;
    int control_mismatches = 0;
    int max_abs_diff = 0;
    bool pass = false;
};

LayoutResult layout_check(int tiles) {
    std::mt19937 rng(20261026u);
    std::uniform_int_distribution<int> dist(-8, 7);
    std::vector<int8_t> hA((size_t)tiles * 16 * 64), hB((size_t)tiles * 64 * 8);
    for (auto& v : hA) v = (int8_t)dist(rng);
    for (auto& v : hB) v = (int8_t)dist(rng);

    std::vector<int32_t> ref((size_t)tiles * 16 * 8);
    for (int tl = 0; tl < tiles; ++tl) {
        const int8_t* a = &hA[(size_t)tl * 16 * 64];
        const int8_t* b = &hB[(size_t)tl * 64 * 8];
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                int32_t s = 0;
                for (int k = 0; k < 64; ++k) s += (int32_t)a[m * 64 + k] * (int32_t)b[k * 8 + n];
                ref[(size_t)tl * 128 + m * 8 + n] = s;
            }
    }

    int8_t *dA = nullptr, *dB = nullptr;
    int32_t* dD = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, hA.size()));
    CUDA_CHECK(cudaMalloc(&dB, hB.size()));
    CUDA_CHECK(cudaMalloc(&dD, ref.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));

    const int blocks = (tiles * 32 + THREADS - 1) / THREADS;
    std::vector<int32_t> out(ref.size());
    LayoutResult r;
    r.tiles = tiles;

    s4_layout_kernel<false><<<blocks, THREADS>>>(dA, dB, dD, tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dD, out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out.size(); ++i) {
        const int diff = std::abs(out[i] - ref[i]);
        if (diff != 0) ++r.mismatches;
        r.max_abs_diff = std::max(r.max_abs_diff, diff);
    }

    s4_layout_kernel<true><<<blocks, THREADS>>>(dA, dB, dD, tiles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dD, out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i] != ref[i]) ++r.control_mismatches;

    r.pass = (r.mismatches == 0) && (r.control_mismatches > 0);
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dD));
    return r;
}

// ------------------------------------------------------------------ 2. MMA throughput

struct OpS4 {
    using Acc = int;
    static constexpr uint32_t FA = 0x12345678u, FB = 0x9ABCDEF0u;
    static constexpr double OPS = 16.0 * 8 * 64 * 2;
    static constexpr const char* NAME = "s4_m16n8k64";
    __device__ __forceinline__ static void run(Acc (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __device__ __forceinline__ static uint32_t bits(Acc v) { return (uint32_t)v; }
};

struct OpS8 {
    using Acc = int;
    static constexpr uint32_t FA = 0x12345678u, FB = 0x9ABCDEF0u;
    static constexpr double OPS = 16.0 * 8 * 32 * 2;
    static constexpr const char* NAME = "s8_m16n8k32";
    __device__ __forceinline__ static void run(Acc (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __device__ __forceinline__ static uint32_t bits(Acc v) { return (uint32_t)v; }
};

struct OpF16 {
    using Acc = float;
    // Two fp16 values per register: 0.5 for A, 1.0 for B, so accumulators stay finite.
    static constexpr uint32_t FA = 0x38003800u, FB = 0x3C003C00u;
    static constexpr double OPS = 16.0 * 8 * 16 * 2;
    static constexpr const char* NAME = "f16_m16n8k16_f32acc";
    __device__ __forceinline__ static void run(Acc (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __device__ __forceinline__ static uint32_t bits(Acc v) { return __float_as_uint(v); }
};

// 8 independent accumulator chains per warp hide MMA latency. Fragments are constant, so
// the timed loop measures tensor-core issue rate without memory traffic.
template <class Op>
__global__ void __launch_bounds__(THREADS) mma_tput_kernel(uint32_t* sink, int iters) {
    typename Op::Acc c[8][4];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) c[s][i] = typename Op::Acc(0);

    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int s = 0; s < 8; ++s) Op::run(c[s], Op::FA, Op::FA, Op::FA, Op::FA, Op::FB, Op::FB);
    }

    uint32_t x = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) x ^= Op::bits(c[s][i]);
    if (x == 0x9E3779B9u) sink[0] = x;
}

struct TputResult {
    double tops = 0.0;
    double ms = 0.0;
    double mmas = 0.0;
};

template <class Op>
TputResult mma_tput(int blocks, int iters, uint32_t* sink) {
    mma_tput_kernel<Op><<<blocks, THREADS>>>(sink, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    std::vector<double> ms;
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaEventRecord(s));
        mma_tput_kernel<Op><<<blocks, THREADS>>>(sink, iters);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, s, e));
        ms.push_back(t);
    }
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaGetLastError());

    TputResult r;
    r.ms = median(ms);
    r.mmas = (double)blocks * WARPS_PER_BLOCK * iters * 8;
    r.tops = r.mmas * Op::OPS / (r.ms * 1e-3) / 1e12;
    std::fprintf(stderr, "[mma] %-22s %8.2f TOPS  (median %.3f ms)\n", Op::NAME, r.tops, r.ms);
    return r;
}

// ------------------------------------------------------------------ 3. dp4a throughput

__global__ void __launch_bounds__(THREADS) dp4a_kernel(uint32_t* sink, int iters) {
    const int a = (int)(threadIdx.x * 0x9E3779B9u + blockIdx.x);
    const int b = (int)(threadIdx.x * 0x85EBCA6Bu + 0x1234567u);
    int c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int s = 0; s < 8; ++s) c[s] = __dp4a(a, b, c[s]);
    }
    uint32_t x = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) x ^= (uint32_t)c[s];
    if (x == 0x9E3779B9u) sink[0] = x;
}

// ------------------------------------------------------------------ 4. DRAM read bandwidth

__global__ void read_kernel(const uint4* __restrict__ p, size_t n16, uint32_t* sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) sink[0] = acc;
}

struct BwResult {
    double warm_gbps = 0.0, cold_gbps = 0.0;
    double warm_us = 0.0, cold_us = 0.0;
};

BwResult read_bw(const uint8_t* weights, size_t bytes, uint8_t* flush, int sms, uint32_t* sink) {
    const size_t n16 = bytes / 16;
    const int blocks = (int)std::min<size_t>((n16 + THREADS - 1) / THREADS, (size_t)sms * 16);
    const uint4* p = reinterpret_cast<const uint4*>(weights);

    read_kernel<<<blocks, THREADS>>>(p, n16, sink);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    std::vector<double> warm, cold;
    for (int r = 0; r < 2 * REPS; ++r) {
        CUDA_CHECK(cudaEventRecord(s));
        read_kernel<<<blocks, THREADS>>>(p, n16, sink);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, s, e));
        warm.push_back(t);
    }
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaMemset(flush, r + 1, FLUSH_BYTES));
        CUDA_CHECK(cudaEventRecord(s));
        read_kernel<<<blocks, THREADS>>>(p, n16, sink);
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, s, e));
        cold.push_back(t);
    }
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaGetLastError());

    BwResult r;
    const double wm = median(warm), cm = median(cold);
    r.warm_us = wm * 1e3;
    r.cold_us = cm * 1e3;
    r.warm_gbps = (double)bytes / (wm * 1e-3) / 1e9;
    r.cold_gbps = (double)bytes / (cm * 1e-3) / 1e9;
    return r;
}

struct Shape {
    const char* name;
    size_t K;
    size_t N;
};

}  // namespace

int main() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int sms = prop.multiProcessorCount;
    const double theoretical_bw = 2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9;
    std::fprintf(stderr, "[device] %s sm_%d%d sms=%d l2=%d MiB\n", prop.name, prop.major, prop.minor,
                 sms, prop.l2CacheSize >> 20);

    uint32_t* sink = nullptr;
    CUDA_CHECK(cudaMalloc(&sink, sizeof(uint32_t)));

    std::fprintf(stderr, "[layout] s4 m16n8k64 vs CPU reference\n");
    const LayoutResult layout = layout_check(4096);
    std::fprintf(stderr, "[layout] mismatches=%d control_mismatches=%d pass=%d\n", layout.mismatches,
                 layout.control_mismatches, (int)layout.pass);

    const int tput_blocks = sms * 4;
    const int tput_iters = 20000;
    const TputResult s4 = mma_tput<OpS4>(tput_blocks, tput_iters, sink);
    const TputResult s8 = mma_tput<OpS8>(tput_blocks, tput_iters, sink);
    const TputResult f16 = mma_tput<OpF16>(tput_blocks, tput_iters, sink);

    std::fprintf(stderr, "[dp4a] throughput\n");
    const int dp_blocks = sms * 4;
    const int dp_iters = 20000;
    dp4a_kernel<<<dp_blocks, THREADS>>>(sink, dp_iters);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ds, de;
    CUDA_CHECK(cudaEventCreate(&ds));
    CUDA_CHECK(cudaEventCreate(&de));
    std::vector<double> dp_ms;
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaEventRecord(ds));
        dp4a_kernel<<<dp_blocks, THREADS>>>(sink, dp_iters);
        CUDA_CHECK(cudaEventRecord(de));
        CUDA_CHECK(cudaEventSynchronize(de));
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, ds, de));
        dp_ms.push_back(t);
    }
    CUDA_CHECK(cudaEventDestroy(ds));
    CUDA_CHECK(cudaEventDestroy(de));
    const double dp_median = median(dp_ms);
    const double dp_ops = (double)dp_blocks * THREADS * dp_iters * 8 * 8;
    const double dp_gops = dp_ops / (dp_median * 1e-3) / 1e9;

    std::fprintf(stderr, "[dram] read bandwidth, peak buffer and decode weight sizes\n");
    uint8_t *weights = nullptr, *flush = nullptr;
    CUDA_CHECK(cudaMalloc(&weights, PEAK_BYTES));
    CUDA_CHECK(cudaMalloc(&flush, FLUSH_BYTES));
    CUDA_CHECK(cudaMemset(weights, 0x5A, PEAK_BYTES));

    const Shape shapes[] = {
        {"lang_qkvo", 4096, 4096},   {"lang_gate_up", 4096, 11008}, {"lang_down", 11008, 4096},
        {"vis_qkvo", 1024, 1024},    {"vis_fc1", 1024, 4096},       {"vis_fc2", 4096, 1024},
    };
    struct BwRow {
        std::string name;
        size_t K, N, bytes;
        BwResult r;
    };
    std::vector<BwRow> rows;
    for (const Shape& sh : shapes) {
        BwRow row{sh.name, sh.K, sh.N, sh.N * sh.K / 2, {}};
        row.r = read_bw(weights, row.bytes, flush, sms, sink);
        std::fprintf(stderr, "[dram] %-14s %9zu B  warm %7.1f GB/s  cold %7.1f GB/s\n", sh.name,
                     row.bytes, row.r.warm_gbps, row.r.cold_gbps);
        rows.push_back(row);
    }
    BwRow peak{"peak_1GiB", 0, 0, PEAK_BYTES, {}};
    peak.r = read_bw(weights, PEAK_BYTES, flush, sms, sink);
    std::fprintf(stderr, "[dram] %-14s %9zu B  warm %7.1f GB/s  cold %7.1f GB/s\n", "peak_1GiB",
                 peak.bytes, peak.r.warm_gbps, peak.r.cold_gbps);
    rows.push_back(peak);

    CUDA_CHECK(cudaFree(weights));
    CUDA_CHECK(cudaFree(flush));
    CUDA_CHECK(cudaFree(sink));

    std::printf("{\n");
    std::printf("  \"device\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sm_count\": %d, "
                "\"l2_bytes\": %d, \"theoretical_bw_gbps\": %.1f},\n",
                prop.name, prop.major, prop.minor, sms, prop.l2CacheSize, theoretical_bw);
    std::printf("  \"layout\": {\"instruction\": \"mma.m16n8k64.s4.s4.s32\", \"tiles\": %d, "
                "\"mismatches\": %d, \"max_abs_diff\": %d, \"control_mismatches\": %d, \"pass\": %s},\n",
                layout.tiles, layout.mismatches, layout.max_abs_diff, layout.control_mismatches,
                layout.pass ? "true" : "false");
    std::printf("  \"mma_throughput\": {\n");
    std::printf("    \"s4_m16n8k64\": {\"tops\": %.2f, \"ms_median\": %.4f, \"mmas\": %.0f},\n", s4.tops, s4.ms,
                s4.mmas);
    std::printf("    \"s8_m16n8k32\": {\"tops\": %.2f, \"ms_median\": %.4f, \"mmas\": %.0f},\n", s8.tops, s8.ms,
                s8.mmas);
    std::printf("    \"f16_m16n8k16_f32acc\": {\"tops\": %.2f, \"ms_median\": %.4f, \"mmas\": %.0f},\n",
                f16.tops, f16.ms, f16.mmas);
    std::printf("    \"ratio_s4_over_s8\": %.3f,\n", s4.tops / s8.tops);
    std::printf("    \"ratio_s4_over_f16\": %.3f\n", s4.tops / f16.tops);
    std::printf("  },\n");
    std::printf("  \"dp4a\": {\"gops\": %.2f, \"ms_median\": %.4f},\n", dp_gops, dp_median);
    std::printf("  \"dram_read\": [\n");
    for (size_t i = 0; i < rows.size(); ++i) {
        const BwRow& w = rows[i];
        std::printf("    {\"name\": \"%s\", \"K\": %zu, \"N\": %zu, \"bytes\": %zu, "
                    "\"warm_us\": %.2f, \"warm_gbps\": %.1f, \"cold_us\": %.2f, \"cold_gbps\": %.1f}%s\n",
                    w.name.c_str(), w.K, w.N, w.bytes, w.r.warm_us, w.r.warm_gbps, w.r.cold_us,
                    w.r.cold_gbps, i + 1 < rows.size() ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
