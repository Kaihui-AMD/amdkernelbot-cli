# Adapted from gpu-mode/reference-kernels, problems/pmpp_v2/vectoradd_py/task.py (commit 7b62f5f1),
# https://github.com/gpu-mode/reference-kernels, licensed under the June 9 Researcher Reciprocity
# License v1.0 (LICENSES/June-9-Researcher-Reciprocity-License-1.0.txt). Changed for amdkernelbot:
# input_t names the preallocated output that generate_input returns as the third tensor.
from typing import TypedDict, TypeVar
import torch


input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)


class TestSpec(TypedDict):
    size: int
    seed: int
