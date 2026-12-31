# amdkernelbot-cli

[English](README.md) | 中文

`akb` 是 amdkernelbot 的选手命令行工具。amdkernelbot 是一个在 AMD Radeon PRO W7900D（RDNA3，gfx1100，ROCm 10.1）上进行的 GPU kernel 比赛：用 PyTorch、Triton 或 HIP 写 kernel，提交一个 Python 文件，查看评测结果和排行榜。题目沿用 KernelBot / [reference-kernels](https://github.com/gpu-mode/reference-kernels) 的格式，题目文件在 [`problems/`](problems)。

## 快速开始

```bash
pip install git+https://github.com/Kaihui-AMD/amdkernelbot-cli
akb register github
akb problems
akb template akb-identity --lang Triton                              # 写出 submission.py
akb submit submission.py --problem akb-identity --mode test          # 只查正确性
akb submit submission.py --problem akb-identity --mode benchmark     # 计时，不排名
akb submit submission.py --problem akb-identity --mode leaderboard   # 正式排名
akb leaderboard akb-identity
```

## 1. 安装和登录

需要 Python 3.9 或更高版本，依赖 `requests` 和 `pyyaml`。如果 pip 报 `externally-managed-environment`（Ubuntu 24.04 的系统 Python 就会），先建一个虚拟环境：`python3 -m venv ~/akb-venv && source ~/akb-venv/bin/activate`（Ubuntu 上需要先装 `python3-venv` 包）。

```bash
pip install git+https://github.com/Kaihui-AMD/amdkernelbot-cli
pip install --upgrade git+https://github.com/Kaihui-AMD/amdkernelbot-cli   # 以后升级
akb --version
```

```bash
akb register github                # 第一次使用，会打开 GitHub 授权页
akb register github --no-browser   # 只打印登录链接（例如在没有桌面的服务器上）
akb reregister github              # 给账号换一个新 token（换机器、配置丢失时）
akb whoami
```

`register` 会打开 GitHub 的授权页。在网页上确认后，让命令继续运行，直到显示 `registered as ...`：它会把比赛服务器的一次加密请求转发给 github.com，完成登录。所以运行 `akb` 的机器要能连上 github.com（直连，或通过 `HTTPS_PROXY` 里的代理）；浏览器可以在另一台电脑上。

token 保存在 `~/.akb.yaml`（`AKB_CONFIG` 可指定其他文件，`AKB_TOKEN` 和 `AKB_API_URL` 可覆盖其中的值）。

## 2. 题目、文件和模板

```bash
akb problems                       # 开放中的题目
akb problems akb-identity          # 用例、时限、计分方式、模板
akb files akb-identity             # 下载 reference.py、task.py、utils.py 和模板到 ./akb-identity
akb template akb-identity --lang HIP -o my_kernel.py
```

![akb problems 和 akb template](docs/images/cli-start.png)

文中的图由一次实跑的 CLI 输出渲染而成：提交 `akb-identity` 的 PyTorch 模板（账号 `demo-readme`）。

提交物是一个定义了 `custom_kernel(data)` 的 Python 文件。`data` 由题目的 `generate_input` 生成，输出由 `check_implementation` 与 `ref_kernel` 比对（都在 `reference.py` 里）。用 `akb files` 下载的文件可以在任意 ROCm GPU 上本地运行参考实现和自己的 kernel。

想先走通流程，可以提交 [`examples/submission.py`](examples/submission.py)，它是 `akb-identity` 的一份完整提交：下载后运行 `akb submit submission.py --problem akb-identity`。它和其他提交一样评测，也占提交次数。

## 3. 提交

```bash
akb submit FILE [--problem NAME] [--mode test|benchmark|leaderboard] [--no-wait] [--full]
akb status ID [--wait] [--full] [--json]
akb list [--problem NAME]
akb code ID [-o FILE]              # 下载自己提交的文件
akb cancel ID
```

| 模式 | 运行内容 | 是否排名 |
|---|---|---|
| `test`（默认） | 编译，然后检查所有 test 用例 | 否 |
| `benchmark` | 编译，然后每个 benchmark 用例检查一次并计时 | 否 |
| `leaderboard` | 编译、test、benchmark、leaderboard，再用 secret 输入跑一遍 test 和 leaderboard | 是 |

只有一道题开放时才能省略 `--problem`。`akb submit` 会一直等到评测结束，状态有变化就打印一行，最后打印结果报告。一次 `test` 提交：

![akb submit --mode test](docs/images/cli-test.png)

一次 `leaderboard` 提交，再看排行榜（越低越好）：

![akb submit --mode leaderboard 和 akb leaderboard](docs/images/cli-leaderboard.png)

`akb code` 取回的就是你当时提交的原文件，不管评测结果如何，文件名也不变；如果当前目录已有同名文件，会存成 `编号-文件名`，例如 `51-submission.py`。只有你自己和组织方能下载。

## 4. 评测流程

每一关都在一台 W7900D 上的新容器里运行，没有网络。任何一关失败，评测即结束。

| 关卡 | 检查内容 | 失败时 |
|---|---|---|
| 提交检查 | 不超过 1 MiB，UTF-8 编码的 Python，能通过语法解析，定义了 `custom_kernel`，不含题目禁止的词（默认是 `stream`） | 提交时直接拒绝 |
| 编译 | `python3 submission.py`（构建 `load_inline` 扩展） | `failed` / `compile_failed`，附编译器输出 |
| test | 每个 test 用例：用 `generate_input` 生成输入，用 `check_implementation` 检查输出 | `failed` / `test_failed`，附不一致的位置 |
| benchmark | 每个 benchmark 用例先检查，再计时 | `failed` / `benchmark_failed` |
| leaderboard | 每个 benchmark 用例先检查，再计时；每次计时调用都换新输入，并检查每次的输出 | `failed` / `leaderboard_failed` |
| secret test、secret leaderboard | 同上，输入来自只有服务器知道的种子 | `failed` / `secret_failed` |

计时方式与 KernelBot 一致：每次调用 `custom_kernel` 前后各记录一个 GPU event；每次调用前先写 512 MiB 数据冲掉缓存；至少计时 3 次。每个用例在以下任一条件满足时停止计时：均值的标准误低于均值的 0.1%、用完题目的 kernel 时间预算、或超过 120 秒。另有两点补充：每个用例开始计时前先调用 3 次且不计入（在新输入上的头几次调用可能偏慢）；比该用例中位数慢 3 倍以上的调用视为同机其他 GPU 造成的干扰，不计入统计（结果里记为 `dropped`）。

- **分数**：取公开 leaderboard 关的结果，单位是秒（CLI 显示为微秒），越小越好。按题目的 `ranking_by` 计算：各 benchmark 均值的几何平均（`geom`）、算术平均（`mean`），或最后一个 benchmark 的均值（`last`）。
- **排行榜**：取你的正式排名提交中最好的一次，而且两个 secret 关都要通过。
- **你能看到的内容**：每关的状态；test 结果和不一致的位置；benchmark 计时；分数；公开各关里你的代码的 stdout 和 stderr（各最多 16 KB）。secret 关只显示是否通过。
- **限制**：同一时间你只有一个提交在运行；每道题每小时最多 30 次 test 和 benchmark 提交、6 次 leaderboard 提交；每天最多 100 次（按 Asia/Shanghai 日期）。基础设施错误（`error`）不计次。

## 5. 规则

每次调用的输出都必须在这次调用内、在默认 stream 上、由这次调用的输入算出。组织方会审查正式排名提交的代码，绕过计时的提交会被判违规，包括但不限于：

- 在其他 stream 上计算，或在 `custom_kernel` 返回之后才发起计算（例如由后台线程发起）；
- 跨调用缓存结果，或为后续调用提前计算；
- 修改评测程序、计时器、参考实现或输入；
- 读取或猜测 secret 输入。

被判违规的提交仍对你可见，并附有原因；排行榜上会改用你的次好成绩。

## 第三方材料

其中三道题和 `utils.py` 改编自 GPU Mode 的 [reference-kernels](https://github.com/gpu-mode/reference-kernels)，许可证见 [NOTICE.md](NOTICE.md)。
