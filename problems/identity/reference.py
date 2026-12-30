"""akb-identity: copy a float16 vector. A smoke test of the whole evaluation path."""

import torch

from task import input_t, output_t
from utils import make_match_reference_exact


def generate_input(size: int, seed: int) -> input_t:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    x = torch.randn(size, device="cuda", dtype=torch.float16, generator=gen)
    out = torch.empty_like(x)
    return x, out


def ref_kernel(data: input_t) -> output_t:
    x, _ = data
    return x.clone()


check_implementation = make_match_reference_exact(ref_kernel)
