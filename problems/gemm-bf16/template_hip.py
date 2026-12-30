from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

# RDNA3's matrix instruction from HIP: __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 multiplies a 16x16
# bfloat16 tile of A by one of B and adds to a 16x16 float32 accumulator, spread over the 32 lanes of
# a wave. Lane l (and l + 16) holds row l % 16 of the A tile and column l % 16 of the B tile; element
# e of the result is row 2 * e + l / 16, column l % 16. B = w.T, so column n of B is row n of w,
# contiguous in memory. One wave computes one 16x16 tile of y, reading x and w straight from global
# memory: a correct starting point, far from the GPU's peak. Rows past M read zeros and are not
# stored. Launched with <<<grid, block>>> on the default device queue, where the timer measures it.
HIP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

__global__ void wmma_linear(const __bf16* __restrict__ x, const __bf16* __restrict__ w, __bf16* __restrict__ y,
                            int M, int N, int K) {
    const int lane = threadIdx.x % 16;
    const int upper = threadIdx.x / 16;
    const int row0 = blockIdx.y * 16;
    const int col0 = blockIdx.x * 16;
    const int a_row = row0 + lane;
    float8 acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        bf16x16 a_frag, b_frag;
        for (int e = 0; e < 16; ++e) {
            a_frag[e] = a_row < M ? x[(int64_t)a_row * K + k0 + e] : (__bf16)0.0f;
            b_frag[e] = w[(int64_t)(col0 + lane) * K + k0 + e];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
    }
    for (int e = 0; e < 8; ++e) {
        const int row = row0 + 2 * e + upper;
        if (row < M) y[(int64_t)row * N + col0 + lane] = (__bf16)acc[e];
    }
}

torch::Tensor linear(torch::Tensor x, torch::Tensor w, torch::Tensor y) {
    const int M = x.size(0), K = x.size(1), N = w.size(0);
    dim3 grid(N / 16, (M + 15) / 16);
    wmma_linear<<<grid, 32>>>(reinterpret_cast<const __bf16*>(x.data_ptr()),
                              reinterpret_cast<const __bf16*>(w.data_ptr()),
                              reinterpret_cast<__bf16*>(y.data_ptr()), M, N, K);
    return y;
}
"""

CPP_SOURCE = "torch::Tensor linear(torch::Tensor x, torch::Tensor w, torch::Tensor y);"

module = load_inline(name="akb_gemm_bf16_hip", cpp_sources=[CPP_SOURCE], cuda_sources=[HIP_SOURCE],
                     functions=["linear"], extra_cuda_cflags=["-O3"], verbose=False)


def custom_kernel(data: input_t) -> output_t:
    x, w, y = data
    return module.linear(x, w, y)
