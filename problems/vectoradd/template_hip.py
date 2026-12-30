from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

# HIP source compiled with load_inline: PyTorch hipifies and builds it with hipcc. The kernel is
# launched with <<<grid, block>>> on the default device queue, where the timer measures it.
HIP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void add_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                           __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __hadd(a[i], b[i]);
}

torch::Tensor add(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    int64_t n = a.numel();
    int threads = 256;
    int64_t blocks = (n + threads - 1) / threads;
    add_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n);
    return out;
}
"""

CPP_SOURCE = "torch::Tensor add(torch::Tensor a, torch::Tensor b, torch::Tensor out);"

module = load_inline(name="akb_vectoradd_hip", cpp_sources=[CPP_SOURCE], cuda_sources=[HIP_SOURCE],
                     functions=["add"], extra_cuda_cflags=["-O3"], verbose=False)


def custom_kernel(data: input_t) -> output_t:
    A, B, output = data
    return module.add(A, B, output)
