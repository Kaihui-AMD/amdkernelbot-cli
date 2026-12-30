import torch

from task import input_t, output_t


def custom_kernel(data: input_t) -> output_t:
    x, w, y = data
    torch.matmul(x, w.t(), out=y)
    return y
