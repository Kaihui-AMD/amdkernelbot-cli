from typing import TypedDict, TypeVar

import torch

# (x, out): x is the input vector, out a preallocated output of the same shape and dtype.
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    size: int
    seed: int
