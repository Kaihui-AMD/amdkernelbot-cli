import torch
import triton
import triton.language as tl

from task import input_t, output_t

BLOCK = 2048


@triton.jit
def block_scan_kernel(x_ptr, y_ptr, sums_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(y_ptr + offsets, tl.cumsum(x, axis=0), mask=mask)
    tl.store(sums_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def add_carries_kernel(y_ptr, carries_ptr, n, BLOCK: tl.constexpr):
    # Launched for blocks 1.., each adds the inclusive scan of the block sums before it.
    pid = tl.program_id(0) + 1
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    carry = tl.load(carries_ptr + pid - 1)
    tl.store(y_ptr + offsets, tl.load(y_ptr + offsets, mask=mask) + carry, mask=mask)


def scan(x: torch.Tensor, y: torch.Tensor) -> None:
    n = x.numel()
    blocks = triton.cdiv(n, BLOCK)
    sums = torch.empty(blocks, device=x.device, dtype=torch.float32)
    block_scan_kernel[(blocks,)](x, y, sums, n, BLOCK=BLOCK)
    if blocks > 1:
        carries = torch.empty_like(sums)
        scan(sums, carries)
        add_carries_kernel[(blocks - 1,)](y, carries, n, BLOCK=BLOCK)


def custom_kernel(data: input_t) -> output_t:
    x, output = data
    scan(x, output)
    return output
