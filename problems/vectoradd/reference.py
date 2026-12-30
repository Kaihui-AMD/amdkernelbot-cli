# Adapted from gpu-mode/reference-kernels, problems/pmpp_v2/vectoradd_py/reference.py (commit 7b62f5f1),
# https://github.com/gpu-mode/reference-kernels, licensed under the June 9 Researcher Reciprocity
# License v1.0 (LICENSES/June-9-Researcher-Reciprocity-License-1.0.txt). Changed for amdkernelbot:
# this notice only.
import torch
from task import input_t, output_t
from utils import DeterministicContext, make_match_reference_exact


def ref_kernel(data: input_t) -> output_t:
    """
    Reference implementation of vector addition using PyTorch.
    Args:
        data: Tuple of tensors [A, B] to be added.
    Returns:
        Tensor containing element-wise sums.
    """
    with DeterministicContext():
        A, B, output = data
        output[...] = A + B
        return output


def generate_input(size: int, seed: int) -> input_t:
    """
    Generates random input tensors of specified shapes.
    Returns:
        Tuple of tensors [A, B] to be added.
    """
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    A = torch.randn(
        size, size, device="cuda", dtype=torch.float16, generator=gen
    ).contiguous()
    B = torch.randn(
        size, size, device="cuda", dtype=torch.float16, generator=gen
    ).contiguous()
    C = torch.empty(size, size, device="cuda", dtype=torch.float16).contiguous()
    return A, B, C


check_implementation = make_match_reference_exact(ref_kernel)
