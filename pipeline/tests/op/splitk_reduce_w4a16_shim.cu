// Test-only shim: exposes the two W4A16 split-K reducers through a C ABI so tests can feed
// them raw fp32 partial buffers. The kernels are compiled from the production source unchanged.
#include "../../../cuda_op/opt2/w4a16_sm120_ops_opt2.cu"

extern "C" void splitk_reduce_gemm(const float* P, __half* Y, long total, int split_k) {
    const int threads = 256;
    w4a16_split_k_reduce_kernel<<<reduce_blocks(total, threads), threads>>>(P, Y, total, split_k);
}

extern "C" void splitk_reduce_gemv(const float* P, __half* Y, long total, int split_k) {
    w4a16_gemv_reduce_kernel<<<reduce_blocks(total, GEMV_RED_THREADS), GEMV_RED_THREADS>>>(P, Y, total, split_k);
}
