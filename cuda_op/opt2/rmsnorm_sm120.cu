// Fused LlamaRMSNorm for decode and prefill: one CTA per row.
// Matches the eager reference: fp32 mean of squares, rsqrt, round to the input dtype,
// then multiply by the fp16 weight with a single rounding.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

constexpr int RMS_THREADS = 256;

__global__ void __launch_bounds__(RMS_THREADS)
rmsnorm_sm120_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                     __half* __restrict__ y, int D, float eps) {
    __shared__ float s_warp[RMS_THREADS / 32];
    __shared__ float s_inv;

    const int tid = threadIdx.x;
    const __half* xr = x + (size_t)blockIdx.x * D;
    __half* yr = y + (size_t)blockIdx.x * D;

    float acc = 0.f;
    for (int i = tid; i < D; i += RMS_THREADS) {
        const float v = __half2float(xr[i]);
        acc += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = acc;
    __syncthreads();

    if (tid < 32) {
        float total = tid < RMS_THREADS / 32 ? s_warp[tid] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
        if (tid == 0) s_inv = rsqrtf(total / D + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int i = tid; i < D; i += RMS_THREADS) {
        const __half normed = __float2half(__half2float(xr[i]) * inv);
        yr[i] = __float2half(__half2float(w[i]) * __half2float(normed));
    }
}

torch::Tensor rmsnorm_sm120(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kHalf,
                "x must be contiguous fp16 [M,D]");
    TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous() && weight.scalar_type() == at::kHalf &&
                    weight.size(0) == x.size(1),
                "weight must be contiguous fp16 [D]");

    auto y = torch::empty_like(x);
    const int M = (int)x.size(0);
    if (M == 0) return y;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    rmsnorm_sm120_kernel<<<M, RMS_THREADS, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), (int)x.size(1), (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_sm120", &rmsnorm_sm120, "fused RMSNorm over the last dim of fp16 [M,D]");
}
