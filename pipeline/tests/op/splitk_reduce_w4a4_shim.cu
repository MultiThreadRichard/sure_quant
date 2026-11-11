// Test-only shim: exposes the W4A4-float split-K reducer through a C ABI (see splitk_reduce_w4a16_shim.cu).
#include "../../../cuda_op/opt2/w4a4_sm120_ops.cu"

extern "C" void splitk_reduce_w4a4(const float* P, __half* Y, long total, int split_k) {
    const long blocks = std::min<long>((total + RED_THREADS - 1) / RED_THREADS, 4096L);
    w4a4_reduce_kernel<<<blocks, RED_THREADS>>>(P, Y, total, split_k);
}
