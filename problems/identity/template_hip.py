import torch
from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

# HIP source compiled with load_inline: PyTorch hipifies and builds it with hipcc. The kernel is
# launched with <<<grid, block>>> on the default device queue, where the timer measures it.
HIP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__global__ void copy_kernel(const __half* __restrict__ x, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}

torch::Tensor copy(torch::Tensor x, torch::Tensor out) {
    int64_t n = x.numel();
    int threads = 256;
    int64_t blocks = (n + threads - 1) / threads;
    copy_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n);
    return out;
}
"""

CPP_SOURCE = "torch::Tensor copy(torch::Tensor x, torch::Tensor out);"

module = load_inline(name="akb_identity_hip", cpp_sources=[CPP_SOURCE], cuda_sources=[HIP_SOURCE],
                     functions=["copy"], extra_cuda_cflags=["-O3"], verbose=False)


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    return module.copy(x, out)
