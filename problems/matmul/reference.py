# Adapted from gpu-mode/reference-kernels, problems/pmpp_v2/matmul_py/reference.py (commit 7b62f5f1),
# https://github.com/gpu-mode/reference-kernels, licensed under the June 9 Researcher Reciprocity
# License v1.0 (LICENSES/June-9-Researcher-Reciprocity-License-1.0.txt). Changed for amdkernelbot:
# the reference multiplies in float32 and rounds once to float16, and the check allows
# rtol=5e-3, atol=1e-2 instead of rtol=1e-5, which a float16 GEMM meets only by repeating the
# reference's own summation order; float32 accumulation passes, float16 accumulation does not.
import torch
from task import input_t, output_t
from utils import make_match_reference, DeterministicContext


def generate_input(m: int, n: int, k: int, seed: int) -> input_t:
    gen = torch.Generator(device='cuda')
    gen.manual_seed(seed)
    a = torch.empty(m, k, device='cuda', dtype=torch.float16)
    a.uniform_(0, 1, generator=gen)
    b = torch.empty(k, n, device='cuda', dtype=torch.float16)
    b.uniform_(0, 1, generator=gen)
    c = torch.empty(m, n, device='cuda', dtype=torch.float16)
    return a, b, c


def ref_kernel(data: input_t) -> output_t:
    with DeterministicContext():
        a, b, c = data
        return (a.float() @ b.float()).half()


check_implementation = make_match_reference(ref_kernel, rtol=5e-3, atol=1e-2)
