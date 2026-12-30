"""akb-gemm-bf16: the linear layer of a transformer, y = x @ w.T, in bfloat16 with float32
accumulation. x holds M tokens of K features; w is the layer's weight as torch.nn.Linear stores
it, N rows of K."""

import torch

from task import input_t, output_t
from utils import DeterministicContext, make_match_reference


def generate_input(m: int, n: int, k: int, seed: int) -> input_t:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.float32, generator=gen).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float32, generator=gen) / k ** 0.5).to(torch.bfloat16)
    y = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    return x, w, y


def ref_kernel(data: input_t) -> output_t:
    with DeterministicContext():
        x, w, _ = data
        return (x.float() @ w.float().t()).to(torch.bfloat16)


# Two correctly rounded bfloat16 results may differ by one unit in the last place (2^-7 of the
# value); bfloat16 accumulation is far outside.
check_implementation = make_match_reference(ref_kernel, rtol=1e-2, atol=1e-2)
