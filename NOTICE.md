# Notices

The files in [`problems/`](problems) contain material adapted from **reference-kernels**,
https://github.com/gpu-mode/reference-kernels (commit `7b62f5f1`), by GPU Mode and the
reference-kernels contributors, licensed under the June 9 Researcher Reciprocity License,
Version 1.0 ([copy](LICENSES/June-9-Researcher-Reciprocity-License-1.0.txt)). The license's
use-based restriction (its Attachment A) applies to these files and to works derived from them.
Every adapted file says so in its header, with what was changed.

| Files here | Adapted from | Changes |
|---|---|---|
| `problems/vectoradd/` | `problems/pmpp_v2/vectoradd_py/` | the platform's task.yml fields; templates added |
| `problems/prefixsum/` | `problems/pmpp_v2/prefixsum_py/` | the platform's task.yml fields; templates added |
| `problems/matmul/` | `problems/pmpp_v2/matmul_py/` | float32 reference rounded once to float16; tolerance rtol=5e-3, atol=1e-2; the platform's task.yml fields; templates added |
| `problems/*/utils.py` | `problems/pmpp_v2/utils.py` | cache flush of 512 MiB for the W7900D's L2 and Infinity Cache; problem-neutral messages |

`verbose_allclose` in `utils.py` was in turn adapted there from LinkedIn's
[Liger-Kernel](https://github.com/linkedin/Liger-Kernel), Copyright 2024 LinkedIn Corporation,
under the BSD 2-Clause License ([copy](LICENSES/BSD-2-Clause-Liger-Kernel.txt)).

The problem format follows [KernelBot](https://github.com/gpu-mode/kernelbot) and
reference-kernels.
