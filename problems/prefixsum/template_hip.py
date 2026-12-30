from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

# A three-step scan: each block scans its tile of THREADS * ITEMS elements and writes the tile's
# sum; the tile sums are scanned the same way (recursively); a last kernel adds to every tile the
# scanned sum of the tiles before it. Kernels are launched with <<<grid, block>>> on the default
# device queue, where the timer measures them.
HIP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>

constexpr int THREADS = 256;
constexpr int ITEMS = 4;
constexpr int TILE = THREADS * ITEMS;

__global__ void block_scan(const float* __restrict__ x, float* __restrict__ y, float* __restrict__ sums,
                           int64_t n) {
    __shared__ float partial[THREADS];
    const int64_t base = (int64_t)blockIdx.x * TILE + threadIdx.x * ITEMS;
    float v[ITEMS];
    float acc = 0.f;
    for (int i = 0; i < ITEMS; ++i) {
        acc += base + i < n ? x[base + i] : 0.f;
        v[i] = acc;
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int offset = 1; offset < THREADS; offset <<= 1) {
        const float t = threadIdx.x >= offset ? partial[threadIdx.x - offset] : 0.f;
        __syncthreads();
        partial[threadIdx.x] += t;
        __syncthreads();
    }
    const float carry = threadIdx.x > 0 ? partial[threadIdx.x - 1] : 0.f;
    for (int i = 0; i < ITEMS; ++i) {
        if (base + i < n) y[base + i] = v[i] + carry;
    }
    if (threadIdx.x == THREADS - 1) sums[blockIdx.x] = partial[THREADS - 1];
}

__global__ void add_carries(float* __restrict__ y, const float* __restrict__ carries, int64_t n) {
    const int64_t tile = blockIdx.x + 1;
    const float carry = carries[tile - 1];
    const int64_t base = tile * TILE + threadIdx.x * ITEMS;
    for (int i = 0; i < ITEMS; ++i) {
        if (base + i < n) y[base + i] += carry;
    }
}

void scan_into(const torch::Tensor& x, torch::Tensor& y) {
    const int64_t n = x.numel();
    const int64_t tiles = (n + TILE - 1) / TILE;
    auto sums = torch::empty({tiles}, x.options());
    block_scan<<<tiles, THREADS>>>(x.data_ptr<float>(), y.data_ptr<float>(), sums.data_ptr<float>(), n);
    if (tiles > 1) {
        auto carries = torch::empty_like(sums);
        scan_into(sums, carries);
        add_carries<<<tiles - 1, THREADS>>>(y.data_ptr<float>(), carries.data_ptr<float>(), n);
    }
}

torch::Tensor scan(torch::Tensor x, torch::Tensor y) {
    scan_into(x, y);
    return y;
}
"""

CPP_SOURCE = "torch::Tensor scan(torch::Tensor x, torch::Tensor y);"

module = load_inline(name="akb_prefixsum_hip", cpp_sources=[CPP_SOURCE], cuda_sources=[HIP_SOURCE],
                     functions=["scan"], extra_cuda_cflags=["-O3"], verbose=False)


def custom_kernel(data: input_t) -> output_t:
    x, output = data
    return module.scan(x, output)
