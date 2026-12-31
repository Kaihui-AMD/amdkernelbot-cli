"""Example submission for the problem akb-identity: copy a float16 vector.

    akb submit submission.py --problem akb-identity --mode test

A submission is one Python file that defines custom_kernel(data). This one uses PyTorch;
`akb template akb-identity --lang Triton` (or HIP) writes the same kernel in the other languages.
"""

from task import input_t, output_t  # the problem's task.py, next to this file during the evaluation


def custom_kernel(data: input_t) -> output_t:
    x, out = data  # the input, and a preallocated output of the same shape and dtype
    out.copy_(x)  # your kernel goes here
    return out
