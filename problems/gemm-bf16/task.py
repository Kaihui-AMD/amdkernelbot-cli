from typing import TypedDict, TypeVar

import torch

# (x, w, y): x of shape (m, k), w of shape (n, k), y a preallocated output of shape (m, n), all bfloat16.
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    m: int
    n: int
    k: int
    seed: int
