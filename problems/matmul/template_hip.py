from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

# RDNA3's matrix instruction from HIP: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 multiplies a 16x16
# float16 tile of A by one of B and adds to a 16x16 float32 accumulator, spread over the 32 lanes of a
# wave. Lane l (and l + 16) holds row l % 16 of the A tile and column l % 16 of the B tile; element e
# of the result is row 2 * e + l / 16, column l % 16. Here one wave computes one 16x16 tile of C,
# reading A and B straight from global memory: a correct starting point, far from the GPU's peak.
# Launched with <<<grid, block>>> on the default device queue, where the timer measures it.
HIP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

__global__ void wmma_matmul(const _Float16* __restrict__ a, const _Float16* __restrict__ b,
                            _Float16* __restrict__ c, int M, int N, int K) {
    const int lane = threadIdx.x % 16;
    const int upper = threadIdx.x / 16;
    const int row0 = blockIdx.y * 16;
    const int col0 = blockIdx.x * 16;
    float8 acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        half16 a_frag, b_frag;
        for (int e = 0; e < 16; ++e) {
            a_frag[e] = a[(int64_t)(row0 + lane) * K + k0 + e];
            b_frag[e] = b[(int64_t)(k0 + e) * N + col0 + lane];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
    }
    for (int e = 0; e < 8; ++e) {
        c[(int64_t)(row0 + 2 * e + upper) * N + col0 + lane] = (_Float16)acc[e];
    }
}

torch::Tensor matmul(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    const int M = a.size(0), K = a.size(1), N = b.size(1);
    dim3 grid(N / 16, M / 16);
    wmma_matmul<<<grid, 32>>>(reinterpret_cast<const _Float16*>(a.data_ptr<at::Half>()),
                              reinterpret_cast<const _Float16*>(b.data_ptr<at::Half>()),
                              reinterpret_cast<_Float16*>(c.data_ptr<at::Half>()), M, N, K);
    return c;
}
"""

CPP_SOURCE = "torch::Tensor matmul(torch::Tensor a, torch::Tensor b, torch::Tensor c);"

module = load_inline(name="akb_matmul_hip", cpp_sources=[CPP_SOURCE], cuda_sources=[HIP_SOURCE],
                     functions=["matmul"], extra_cuda_cflags=["-O3"], verbose=False)


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    return module.matmul(a, b, c)
