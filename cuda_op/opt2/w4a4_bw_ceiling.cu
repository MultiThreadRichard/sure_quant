// w4a4_bw_ceiling.cu -- per-shape cold DRAM read bandwidth ceiling for the W4A4 decode GEMV.
//
// Each shape reads bytes = N*K/2 (packed int4 weight) + N*(K/128)*2 (fp16 group scales), treated
// as one contiguous region. For every shape the benchmark sweeps threads/block x blocks/SM x
// unroll (independent 16-byte loads in flight per thread). Before every timed run L2 is flushed
// with a 512 MiB memset that is ordered before the start event, so it is outside the timed region.
// The timed kernel is launched through a single-node CUDA Graph between cudaEvent start/stop.
//
// Prints one JSON object on stdout. Progress goes to stderr.
// "--ncu-probe" launches one read kernel and exits; the wrapper uses it to check ncu permissions.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr int REPS_SWEEP = 30;
constexpr int REPS_CONFIRM = 50;
constexpr int REPS_WARMUP = 3;
constexpr size_t PEAK_BYTES = size_t(1) << 30;
constexpr size_t FLUSH_BYTES = size_t(512) << 20;

const int THREAD_CHOICES[] = {128, 256, 512};
const int BPSM_CHOICES[] = {1, 2, 3, 4, 6, 8, 12, 16};
const int UNROLL_CHOICES[] = {2, 4, 8, 16};

struct Stats {
    double median = 0.0, min = 0.0, mean = 0.0, cv_pct = 0.0;
};

Stats summarize(std::vector<double> v) {
    Stats s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.min = v.front();
    s.median = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / (double)n;
    double ss = 0.0;
    for (double x : v) ss += (x - s.mean) * (x - s.mean);
    const double sd = n > 1 ? std::sqrt(ss / (double)(n - 1)) : 0.0;
    s.cv_pct = s.mean > 0.0 ? 100.0 * sd / s.mean : 0.0;
    return s;
}

double gbps(size_t bytes, double us) {
    return us > 0.0 ? (double)bytes / (us * 1e-6) / 1e9 : 0.0;
}

// ------------------------------------------------------------------ kernels

// Fills the buffer with a hash pattern so the DRAM data is not a constant.
__global__ void fill_hash(uint4* __restrict__ p, size_t n16) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        uint32_t x = (uint32_t)i * 0x9E3779B9u ^ 0x85EBCA6Bu;
        x ^= x >> 15;
        x *= 0x2C1B3C6Du;
        x ^= x >> 12;
        p[i] = make_uint4(x, x * 3u + 1u, x ^ 0x5A5A5A5Au, x * 7u + 3u);
    }
}

// Grid-stride read. Each iteration issues U independent 16-byte loads per thread before any of
// them is consumed, then XOR-reduces them. The sink write depends on the reduced data, so the
// compiler cannot remove the loads.
template <int U>
__global__ void __launch_bounds__(512) read_kernel(const uint4* __restrict__ p, size_t n16,
                                                   uint32_t* sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    for (; i < n16; i += stride * U) {
        uint4 v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const size_t idx = i + (size_t)j * stride;
            v[j] = (idx < n16) ? __ldg(p + idx) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < U; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
    }
    if (acc == 0x9E3779B9u) sink[0] = acc;
}

// Same launch shape, no work. Its graph time is the fixed launch/event overhead.
__global__ void null_kernel(uint32_t* sink, uint32_t x) {
    if (x == 0x9E3779B9u) sink[0] = x;
}

template <int U>
int occ_for(int threads) {
    int n = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, read_kernel<U>, threads, 0));
    return n;
}

int occupancy(int unroll, int threads) {
    switch (unroll) {
        case 2: return occ_for<2>(threads);
        case 4: return occ_for<4>(threads);
        case 8: return occ_for<8>(threads);
        default: return occ_for<16>(threads);
    }
}

void launch_read(int unroll, int grid, int threads, const uint4* p, size_t n16, uint32_t* sink,
                 cudaStream_t st) {
    switch (unroll) {
        case 2: read_kernel<2><<<grid, threads, 0, st>>>(p, n16, sink); break;
        case 4: read_kernel<4><<<grid, threads, 0, st>>>(p, n16, sink); break;
        case 8: read_kernel<8><<<grid, threads, 0, st>>>(p, n16, sink); break;
        default: read_kernel<16><<<grid, threads, 0, st>>>(p, n16, sink); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ timing

template <class F>
cudaGraphExec_t capture_graph(cudaStream_t st, F&& launch) {
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch(st);
    cudaGraph_t g = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    return exec;
}

// Each rep: L2 flush (memset, before the start event) -> start event -> graph launch -> stop event.
std::vector<double> measure(cudaGraphExec_t exec, uint8_t* flush, cudaStream_t st, cudaEvent_t s,
                            cudaEvent_t e, int reps) {
    std::vector<double> us;
    us.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaMemsetAsync(flush, r + 1, FLUSH_BYTES, st));
        CUDA_CHECK(cudaEventRecord(s, st));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaEventRecord(e, st));
        CUDA_CHECK(cudaEventSynchronize(e));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        us.push_back((double)ms * 1000.0);
    }
    return us;
}

struct Shape {
    std::string name;
    size_t K, N, bytes;
};

struct Row {
    int threads, bpsm, grid, unroll, occ;
    Stats s;
    double gbps_median;
};

struct ShapeResult {
    Shape shape;
    Row best;
    Stats confirm;
    double confirm_gbps;
    Stats null_stats;
    std::vector<Row> rows;
};

}  // namespace

int main(int argc, char** argv) {
    const bool probe = argc > 1 && std::strcmp(argv[1], "--ncu-probe") == 0;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (std::strstr(prop.name, "6000D") == nullptr) {
        std::fprintf(stderr, "wrong device: %s (expected RTX 6000D)\n", prop.name);
        return 2;
    }
    int mem_clk_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    const double theoretical_gbps = 2.0 * mem_clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;
    const int sms = prop.multiProcessorCount;

    uint32_t* sink = nullptr;
    CUDA_CHECK(cudaMalloc(&sink, sizeof(uint32_t)));

    if (probe) {
        const size_t n16 = (size_t)64 << 20 >> 4;
        uint8_t* buf = nullptr;
        CUDA_CHECK(cudaMalloc(&buf, (size_t)64 << 20));
        fill_hash<<<sms * 4, 256>>>(reinterpret_cast<uint4*>(buf), n16);
        CUDA_CHECK(cudaDeviceSynchronize());
        read_kernel<8><<<sms * 4, 256>>>(reinterpret_cast<const uint4*>(buf), n16, sink);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::fprintf(stderr, "ncu-probe: kernel completed\n");
        CUDA_CHECK(cudaFree(buf));
        CUDA_CHECK(cudaFree(sink));
        return 0;
    }

    std::fprintf(stderr, "[bw] device %s, cc %d.%d, %d SMs, L2 %d MiB, theoretical %.1f GB/s\n",
                 prop.name, prop.major, prop.minor, sms, prop.l2CacheSize >> 20, theoretical_gbps);

    // One 1 GiB buffer; each shape reads a prefix of it, so its bytes start at the same alignment.
    uint8_t* buf = nullptr;
    uint8_t* flush = nullptr;
    CUDA_CHECK(cudaMalloc(&buf, PEAK_BYTES));
    CUDA_CHECK(cudaMalloc(&flush, FLUSH_BYTES));
    fill_hash<<<sms * 8, 512>>>(reinterpret_cast<uint4*>(buf), PEAK_BYTES / 16);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    auto make_shape = [](const char* name, size_t K, size_t N) {
        Shape sh;
        sh.name = name;
        sh.K = K;
        sh.N = N;
        sh.bytes = N * K / 2 + N * (K / 128) * 2;
        return sh;
    };
    const std::vector<Shape> shapes = {
        make_shape("lang_qkvo", 4096, 4096),   make_shape("lang_gate_up", 4096, 11008),
        make_shape("lang_down", 11008, 4096),  make_shape("vis_qkvo", 1024, 1024),
        make_shape("vis_fc1", 1024, 4096),     make_shape("vis_fc2", 4096, 1024),
        Shape{"peak_1GiB", 0, 0, PEAK_BYTES},
    };

    std::vector<ShapeResult> results;
    for (const Shape& sh : shapes) {
        const size_t n16 = sh.bytes / 16;
        const uint4* p = reinterpret_cast<const uint4*>(buf);
        std::fprintf(stderr, "[bw] %-12s bytes=%zu\n", sh.name.c_str(), sh.bytes);

        ShapeResult res;
        res.shape = sh;
        res.best.s.median = 1e300;

        for (int threads : THREAD_CHOICES) {
            for (int bpsm : BPSM_CHOICES) {
                for (int unroll : UNROLL_CHOICES) {
                    const long long need = ((long long)n16 + threads - 1) / threads;
                    int grid = (int)std::min<long long>((long long)sms * bpsm, need);
                    grid = std::max(grid, 1);
                    const int occ = occupancy(unroll, threads);
                    cudaGraphExec_t exec = capture_graph(st, [&](cudaStream_t x) {
                        launch_read(unroll, grid, threads, p, n16, sink, x);
                    });
                    measure(exec, flush, st, ev_s, ev_e, REPS_WARMUP);
                    const Stats s = summarize(measure(exec, flush, st, ev_s, ev_e, REPS_SWEEP));
                    CUDA_CHECK(cudaGraphExecDestroy(exec));

                    Row row{threads, bpsm, grid, unroll, occ, s, gbps(sh.bytes, s.median)};
                    res.rows.push_back(row);
                    if (s.median < res.best.s.median) res.best = row;
                    std::fprintf(stderr,
                                 "[bw]   thr=%3d bpsm=%2d grid=%5d U=%2d occ=%2d  med=%9.2f us  "
                                 "min=%9.2f us  cv=%5.2f%%  %8.1f GB/s\n",
                                 threads, bpsm, grid, unroll, occ, s.median, s.min, s.cv_pct,
                                 row.gbps_median);
                }
            }
        }

        // Confirm the winning config with fresh reps, and time an empty kernel with the same
        // launch shape to see the fixed overhead.
        const Row& b = res.best;
        cudaGraphExec_t exec = capture_graph(st, [&](cudaStream_t x) {
            launch_read(b.unroll, b.grid, b.threads, p, n16, sink, x);
        });
        measure(exec, flush, st, ev_s, ev_e, REPS_WARMUP);
        res.confirm = summarize(measure(exec, flush, st, ev_s, ev_e, REPS_CONFIRM));
        res.confirm_gbps = gbps(sh.bytes, res.confirm.median);
        CUDA_CHECK(cudaGraphExecDestroy(exec));

        exec = capture_graph(st, [&](cudaStream_t x) {
            null_kernel<<<b.grid, b.threads, 0, x>>>(sink, 0u);
        });
        measure(exec, flush, st, ev_s, ev_e, REPS_WARMUP);
        res.null_stats = summarize(measure(exec, flush, st, ev_s, ev_e, REPS_CONFIRM));
        CUDA_CHECK(cudaGraphExecDestroy(exec));

        std::fprintf(stderr,
                     "[bw] %-12s BEST thr=%d bpsm=%d grid=%d U=%d  med=%.2f us  min=%.2f us  "
                     "cv=%.2f%%  cold=%.1f GB/s | confirm med=%.2f us cv=%.2f%% %.1f GB/s | "
                     "null med=%.2f us\n",
                     sh.name.c_str(), b.threads, b.bpsm, b.grid, b.unroll, b.s.median, b.s.min,
                     b.s.cv_pct, b.gbps_median, res.confirm.median, res.confirm.cv_pct,
                     res.confirm_gbps, res.null_stats.median);
        results.push_back(res);
    }

    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaStreamDestroy(st));
    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(flush));
    CUDA_CHECK(cudaFree(sink));

    std::printf("{\n");
    std::printf("  \"device\": {\"name\": \"%s\", \"cc\": \"%d.%d\", \"sm_count\": %d, "
                "\"l2_bytes\": %d, \"theoretical_bw_gbps\": %.1f},\n",
                prop.name, prop.major, prop.minor, sms, prop.l2CacheSize, theoretical_gbps);
    std::printf("  \"method\": {\"timing\": \"cudaEvent around cudaGraphLaunch (single kernel node)\", "
                "\"cold\": \"memset 512 MiB before each rep, outside timed region\", "
                "\"reps_sweep\": %d, \"reps_confirm\": %d, "
                "\"bytes_definition\": \"N*K/2 + N*(K/128)*2\"},\n",
                REPS_SWEEP, REPS_CONFIRM);
    std::printf("  \"shapes\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const ShapeResult& r = results[i];
        const Row& b = r.best;
        std::printf("    {\n");
        std::printf("      \"name\": \"%s\", \"K\": %zu, \"N\": %zu, \"bytes\": %zu,\n",
                    r.shape.name.c_str(), r.shape.K, r.shape.N, r.shape.bytes);
        std::printf("      \"best\": {\"threads\": %d, \"blocks_per_sm\": %d, \"grid\": %d, "
                    "\"unroll\": %d, \"resident_blocks_per_sm\": %d},\n",
                    b.threads, b.bpsm, b.grid, b.unroll, b.occ);
        std::printf("      \"median_us\": %.3f, \"min_us\": %.3f, \"cv_pct\": %.2f, "
                    "\"cold_gbps\": %.1f, \"min_gbps\": %.1f,\n",
                    b.s.median, b.s.min, b.s.cv_pct, b.gbps_median, gbps(r.shape.bytes, b.s.min));
        std::printf("      \"confirm\": {\"reps\": %d, \"median_us\": %.3f, \"min_us\": %.3f, "
                    "\"cv_pct\": %.2f, \"cold_gbps\": %.1f},\n",
                    REPS_CONFIRM, r.confirm.median, r.confirm.min, r.confirm.cv_pct, r.confirm_gbps);
        std::printf("      \"null_kernel_median_us\": %.3f,\n", r.null_stats.median);
        std::printf("      \"sweep\": [\n");
        for (size_t j = 0; j < r.rows.size(); ++j) {
            const Row& w = r.rows[j];
            std::printf("        {\"threads\": %d, \"blocks_per_sm\": %d, \"grid\": %d, "
                        "\"unroll\": %d, \"resident_blocks_per_sm\": %d, \"median_us\": %.3f, "
                        "\"min_us\": %.3f, \"cv_pct\": %.2f, \"cold_gbps\": %.1f}%s\n",
                        w.threads, w.bpsm, w.grid, w.unroll, w.occ, w.s.median, w.s.min,
                        w.s.cv_pct, w.gbps_median, j + 1 < r.rows.size() ? "," : "");
        }
        std::printf("      ]\n");
        std::printf("    }%s\n", i + 1 < results.size() ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
