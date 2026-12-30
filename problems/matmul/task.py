# Adapted from gpu-mode/reference-kernels, problems/pmpp_v2/matmul_py/task.py (commit 7b62f5f1),
# https://github.com/gpu-mode/reference-kernels, licensed under the June 9 Researcher Reciprocity
# License v1.0 (LICENSES/June-9-Researcher-Reciprocity-License-1.0.txt). Changed for amdkernelbot:
# this notice only.
import torch
from typing import TypeVar, TypedDict

input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor])
output_t = TypeVar("output_t", bound=torch.Tensor)

class TestSpec(TypedDict):
    m: int
    n: int
    k: int
    seed: int
