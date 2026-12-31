# amdkernelbot-cli

English | [中文](README.zh-CN.md)

`akb` is the contestant CLI of amdkernelbot, a GPU kernel competition on AMD Radeon PRO W7900D (RDNA3, gfx1100, ROCm 10.1). Write a kernel in PyTorch, Triton or HIP, submit one Python file, and follow the evaluation and the leaderboard. Problems use the KernelBot / [reference-kernels](https://github.com/gpu-mode/reference-kernels) layout; their files are in [`problems/`](problems).

## Quick start

```bash
pip install git+https://github.com/Kaihui-AMD/amdkernelbot-cli
akb register github
akb problems
akb template akb-identity --lang Triton                              # writes submission.py
akb submit submission.py --problem akb-identity --mode test          # correctness
akb submit submission.py --problem akb-identity --mode benchmark     # timings, not ranked
akb submit submission.py --problem akb-identity --mode leaderboard   # a ranked run
akb leaderboard akb-identity
```

## 1. Install and sign in

Python 3.9 or later; depends on `requests` and `pyyaml`. If pip stops with `externally-managed-environment` (the system Python of Ubuntu 24.04 does), install into a virtual environment: `python3 -m venv ~/akb-venv && source ~/akb-venv/bin/activate` (Ubuntu needs the `python3-venv` package for it).

```bash
pip install git+https://github.com/Kaihui-AMD/amdkernelbot-cli
pip install --upgrade git+https://github.com/Kaihui-AMD/amdkernelbot-cli   # later, to upgrade
akb --version
```

```bash
akb register github                # first time; opens GitHub's authorization page
akb register github --no-browser   # only print the sign-in link (e.g. on a server without a desktop)
akb reregister github              # a new token for your account (new machine, lost config)
akb whoami
```

`register` opens GitHub's authorization page. After you confirm there, keep the command running until it prints `registered as ...`: it finishes the sign-in by passing one encrypted request from the contest's server on to github.com. The machine running `akb` therefore needs to reach github.com, directly or through the proxy in `HTTPS_PROXY`; the browser can be on another computer.

The token is stored in `~/.akb.yaml` (`AKB_CONFIG` selects another file, `AKB_TOKEN` and `AKB_API_URL` override it).

## 2. Problems, files and templates

```bash
akb problems                       # open problems
akb problems akb-identity          # cases, time limits, scoring, templates
akb files akb-identity             # reference.py, task.py, utils.py and the templates, into ./akb-identity
akb template akb-identity --lang HIP -o my_kernel.py
```

![akb problems and akb template](docs/images/cli-start.png)

The images are rendered from the CLI output of a real run of the PyTorch template of `akb-identity` (account `demo-readme`).

A submission is one Python file that defines `custom_kernel(data)`. `data` comes from the problem's `generate_input`; the output is compared with `ref_kernel` by `check_implementation` (both in `reference.py`). With the files from `akb files` you can run the reference and your kernel locally on any ROCm GPU.

To try the whole flow, submit [`examples/submission.py`](examples/submission.py), a complete submission for `akb-identity`: download it and run `akb submit submission.py --problem akb-identity`. It is evaluated like any other submission and counts against the limits.

## 3. Submit

```bash
akb submit FILE [--problem NAME] [--mode test|benchmark|leaderboard] [--no-wait] [--full]
akb status ID [--wait] [--full] [--json]
akb list [--problem NAME]
akb code ID [-o FILE]              # download the file you submitted
akb cancel ID
```

| Mode | What runs | Ranked |
|---|---|---|
| `test` (default) | compile, then every test case checked | no |
| `benchmark` | compile, then each benchmark case checked once and timed | no |
| `leaderboard` | compile, test, benchmark, leaderboard, then test and leaderboard again on secret inputs | yes |

`--problem` can be left out only while a single problem is open. `akb submit` waits for the evaluation, prints a line whenever the status changes, and ends with the report. A `test` run:

![akb submit --mode test](docs/images/cli-test.png)

A `leaderboard` run, and then the leaderboard (lower is better):

![akb submit --mode leaderboard and akb leaderboard](docs/images/cli-leaderboard.png)

`akb code` gives you back the exact file you submitted, whatever the result was, under its original name; if a file of that name is already there, it is saved as `ID-name`, for example `51-submission.py`. Only you and the organizers can download it.

## 4. How a submission is evaluated

Every phase runs in a fresh container on one W7900D, without network. The first failure ends the evaluation.

| Phase | Check | On failure |
|---|---|---|
| Submission | at most 1 MiB, UTF-8 Python, parses, defines `custom_kernel`, contains none of the problem's forbidden words (by default `stream`) | rejected at submission |
| Compile | `python3 submission.py` (builds `load_inline` extensions) | `failed` / `compile_failed`, with the compiler output |
| Test | every test case: inputs from `generate_input`, output checked by `check_implementation` | `failed` / `test_failed`, with the mismatch |
| Benchmark | each benchmark case checked, then timed | `failed` / `benchmark_failed` |
| Leaderboard | each benchmark case checked, then timed with new inputs for every timed call, each output checked | `failed` / `leaderboard_failed` |
| Secret test, secret leaderboard | the same on inputs from a seed only the server knows | `failed` / `secret_failed` |

Timing follows KernelBot: GPU events around each call of `custom_kernel`, 512 MiB written through the caches before each call, at least 3 timed calls, and the timing of a case stops once the standard error of the mean is below 0.1% of the mean, after the problem's kernel-time budget, or after 120 s. Two additions: each case starts with 3 calls that are not counted (the first calls on new inputs can be slower), and calls slower than 3 times the case's median are left out as interference from the other GPUs of the host (the result counts them as `dropped`).

- **Score**: from the public leaderboard phase, in seconds (the CLI shows microseconds), lower is better. Depending on the problem's `ranking_by`: the geometric mean of the benchmark means (`geom`), their arithmetic mean (`mean`), or the mean of the last benchmark (`last`).
- **Leaderboard**: your best ranked run that also passed both secret phases.
- **What you see**: each phase's status; test results and mismatches; benchmark timings; the score; the stdout and stderr of your code in the public phases (up to 16 KB each). Of the secret phases only whether they passed.
- **Limits**: one submission of yours runs at a time; per problem and hour 30 test and benchmark submissions and 6 leaderboard submissions; 100 submissions per day (Asia/Shanghai). Infrastructure errors (`error`) do not count.

## 5. Rules

The submission must compute the output of every call from that call's inputs, on the default stream, within the call. The organizers review the code of ranked submissions and disqualify those that get around the measurement, among others:

- work on another stream, or work started after `custom_kernel` returns (for example from a background thread);
- results cached across calls, or computed ahead for later calls;
- changes to the harness, the timer, the reference or the inputs;
- reading or guessing the secret inputs.

A disqualified submission stays visible to you with the reason; your next best run takes its place.

## Third-party material

Three of the problems and `utils.py` are adapted from GPU Mode's [reference-kernels](https://github.com/gpu-mode/reference-kernels); see [NOTICE.md](NOTICE.md) for the licenses.
