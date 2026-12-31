<div align="center">

# <a href="https://github.com/redai-studio/RedRSI-Serve"><img src="./assets/rednote_icon.png" alt="RedNote" width="36" height="36" align="absmiddle" /></a> RedRSI-Serve

**A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving**<br>
<sub>面向生产级大模型推理服务的可信、高效率、自进化多智能体 RSI 系统</sub>

[![项目主页](https://img.shields.io/badge/项目主页-进化直播台_%2B_教程-fe2345.svg)](https://redai-studio.github.io/RedRSI-Serve/?lang=zh)
[![arXiv](https://img.shields.io/badge/arXiv-2612.18163-b31b1b.svg)](https://arxiv.org/abs/2612.18163)
[![技术报告 PDF](https://img.shields.io/badge/技术报告-PDF-a61c2b.svg)](./docs/RedRSI-Serve_Technical_Report.pdf)
[![开源引擎](https://img.shields.io/badge/开源引擎-热更新基础引擎_%2B_8大场景优化包-1e3a8a.svg)](./engines/README_zh.md)
[![核心零外部依赖](https://img.shields.io/badge/核心控制面依赖-零第三方_Pip_包-0f766e.svg)](./pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

[**English**](./README.md) · [**中文文档**](./README_zh.md) · [**🌐 项目主页与进化直播台**](https://redai-studio.github.io/RedRSI-Serve/?lang=zh) · [**📝 arXiv (2612.18163)**](https://arxiv.org/abs/2612.18163) · [**📄 技术报告全文 (PDF)**](./docs/RedRSI-Serve_Technical_Report.pdf) · [**报告导读 (`docs/technical_report/`)**](./docs/technical_report/README_zh.md) · [**🤖 AI 一键复现接口 (`AGENTS.md`)**](./AGENTS.md) · [**开源引擎 (`engines/`)**](./engines/README_zh.md)

<img src="./assets/figures/fig_teaser_overview.png" width="100%" alt="RedRSI-Serve 总体加速速率、受控三臂对比加速比与长程优化上限" />

</div>

---

## 🔥 最新动态

- **`[2026-12-22]`** ⚡ **热更新基础引擎预加速基底升级（`v1.2`）**：全面升级 [5 大热更新基础引擎](./engines/README_zh.md)（`kunlun-sglang-hotswap` / `sglang-hotswap` / `vllm-hotswap` / `vllm-ascend-hotswap` / `ppu-sglang-hotswap`），预集成 AST 校验无损加速基底——开箱解锁昆仑芯 `P800` XPU 静态解码图、原生 C++ `kunlun_ops` GDN/Norm/MoE 桥接、BF16 XBLAS 稀疏注意力、智能 `TP×DP` 多副本拓扑及 SGLang/vLLM 调度采样快速路径（学术受控消融可加 `--minimal-baseline` 回退纯原生 `1.00×` 基线）。
- **`[2026-12-22]`** 🧩 **国产算力生态扩容与 `v1.1` 发布**：新增昆仑芯 **`P800` XPU**（[`kunlun-sglang-hotswap`](./engines/hotswap-runtime/kunlun-sglang-hotswap/)，[#7](https://github.com/redai-studio/RedRSI-Serve/issues/7)）与平头哥 **`PPU-ZW810E`**（[`ppu-sglang-hotswap`](./engines/hotswap-runtime/ppu-sglang-hotswap/)，[#9](https://github.com/redai-studio/RedRSI-Serve/pull/9)）热更新与自动探测一等支持，并合入热更新调用计数与冷启动容错修复（[#6](https://github.com/redai-studio/RedRSI-Serve/issues/6)）。
- **`[2026-12-15]`** 🌐 **项目展示主页与进化直播台上线**：发布中英双语 [项目主页与 8 场景进化轨迹回放台](https://redai-studio.github.io/RedRSI-Serve/?lang=zh) 及零门槛上手教程。
- **`[2026-12-11]`** 📄 **技术报告正式上线 arXiv**：[*RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving*](https://arxiv.org/abs/2612.18163)。
- **`[2026-12-11]`** 🚀 **RedRSI-Serve `v1.0` 正式开源**：发布多智能体 RSI 控制面、三层热更新基础引擎（`SGLang` / `vLLM` / `vLLM-Ascend`）及 [8 大场景无损优化引擎包](./engines/README_zh.md)。

---

## 项目简介

**RedRSI-Serve** 是面向生产级大模型（LLM）与多模态视觉语言模型（VLM）推理服务的端到端 **基础设施递归自我进化（Infra RSI）** 开源系统，原生适配 **SGLang**、**vLLM** 与 **vLLM-Ascend**。在不修改预训练权重、严格保障端到端数值无损的前提下，RedRSI-Serve 将 **内外双环自进化多 Agent 工作流架构** 与 **面向 RSI 定制的高速热更新推理引擎运行时** 深度协同：

- **`100%` 零崩溃无损执行、`1.5×–3.9×`（平均 `2.5×`）加速器有效利用率提升与最高 `5.8×` 收敛提速**：从完全一致的公开版原生开箱基线（`1.00×`）出发，在受控在线服务中取得最高 **`4.73×`** 无损加速、高并发 Batch 最高 **`4.46×`** 无损加速，在 NVIDIA Hopper（`H800`、`H20`）、大显存 GPU 节点（`GPU-HM`）及华为昇腾（`Ascend 910C`、`Ascend 950DT`）集群上全面超越 `Direct-Goal` 与串行 `Sequential` 基线。
- **`16× Ascend 950DT` 从零起步长程无损进化 `19.2×`（`0.50 → 9.60 QPS`，超越人类专家基线 `3.0×`）**：在 `Qwen-VL` 多模态 Agent 真实长上下文负载（平均 `~40K` 输入、原生满分辨率视觉特征零剪枝）下历经 160 轮自主合成 23 个无损里程碑，同时满足 4 项尾延迟 SLO 且 `>2,000` 题线上准确率 `100%` 通过。
- **单轮验证耗时最高压缩 `90%`、端到端评测提速 `7.9×`（`188.3s → 23.9s`）**：通过 `Tier-1`（`~1s` 策略热刷新）、`Tier-2`（`~10s` 代码与静态图原地热切换）与 `Tier-3`（`~30s` 零磁盘 I/O 常驻 IPC 权重/编译图缓存快速重启）彻底消除冷重启等待气泡。
- **同步开源热更新基础引擎与 8 大场景无损优化引擎包（[`engines/`](./engines/README_zh.md)）**：严格采用 **“公开版上游引擎起点 + 纯净无损 `*.patch` 补丁 + 中英双语逐项修改说明”** 发布，方便用户一键跑通全流程或直接部署最优引擎。

---

## 系统架构总览（Architecture Overview）

<p align="center">
  <img src="./assets/figures/fig_system_architecture.png" width="100%" alt="RedRSI-Serve 整体系统流水线与内外双环自进化工作流架构" />
</p>

如上图所示，**RedRSI-Serve** 由四大核心子系统与内外双环工作流进化机制组成：

1. **多 Agent 自进化工作流池（内外双环进化）**：
   - *内环并行执行*：多个领域专家 Agent 流（算子核函数、计算图与投机解码、请求批调度、模型层、集合通信与并行拓扑）在 CPU 上并行运行各自可进化的工作流，并根据实时 Profiler 瓶颈迁移在线动态增删角色（`+Add / -Prune`）。
   - *外环跨轮元进化*：前沿审计大模型跨部署分析完整执行轨迹（`./redrsi-serve evolve`），在严格单调 Pareto 分支回滚机制下联合进化活跃 Agent 组合、单 Agent 工作流阶段以及带前置条件标签的硬件作用域 Markdown 经验库。
2. **零信任引擎内修改沙盒与异步 CPU 编译隐藏**：
   - 将所有写入严格限制在合法的推理引擎代码层内（模型权重、测速驱动与黄金参考输出只读保护）；在加速器执行当前评测的同时于后台异步完成下一候选的 AST 校验与算子编译；并强制执行两级 **端到端无损精度验收门禁（$\overline{\Delta p}$）**（调度/路由改动要求 $\overline{\Delta p}=0.0000$ 比特级完全一致；低精度算子严格限制在硬件并发噪声基线 $\overline{\Delta p} \le \varepsilon_{\text{cal}}$ 内，越界立即原子回滚）。
3. **时间感知验证任务调度器（Verification Task Scheduler）**：
   - 针对耗时差异巨大的验证任务（秒级热刷新 vs. 半分钟级拓扑重启），采用带线性老化（Aging）的最短作业优先（SJF）调度，消除多 Agent 与共享 GPU/NPU 集群之间的双向等待气泡。
4. **面向 RSI 定制的热更新推理引擎运行时（`Tier-1 / Tier-2 / Tier-3` + 常驻缓存）**：

<p align="center">
  <img src="./assets/figures/fig_hotswap_runtime.png" width="94%" alt="面向 RSI 定制的三层热更新推理引擎与常驻权重/编译图缓存" />
</p>

---

## 快速开始（Quick Start）

如果全量压测耗时较长，可按需启用[候选压测超时与自适应复测](docs/benchmark_policy.md)。两个开关默认关闭。

候选验证顺序默认启用只记录、不改变调度的[候选优先级策略](docs/CANDIDATE_PRIORITY.md)（`--priority-mode shadow`）；传入 `--priority-mode off` 可关闭记录。排序不改变任何质量、SLO 或采纳门槛。

RedRSI-Serve 核心控制面、调度器、终端 TUI 与网页可视化面板 **零第三方 `pip` 依赖**（纯 Python $\ge 3.9$ 标准库即可运行），并自动探测 Pod 内置推理 Python 环境（如 `/opt/sglang/bin/python`、`/opt/vllm/bin/python`、昇腾 CANN Python 或 `python3`）。

| 启动路线 | 适用环境 | 是否需要大模型 API Key | 一行入口命令 |
| :--- | :---: | :---: | :--- |
| **路线 1：🤖 让 AI Agent 一键自动运行**（推荐） | GPU / NPU Pod（或无卡预检） | 真机 RSI 需要 | 复制下方提示词 → 自动走 [`AGENTS.md`](./AGENTS.md) + `./redrsi-serve doctor --json` |
| **路线 2：🚀 在已有 GPU/NPU Pod 上手动启动自主优化** | 已装 `sglang` / `vllm` / `vllm-ascend` 的 Pod | 需要（填 `.redrsi.env`） | `./redrsi-serve doctor --lang zh` → `./redrsi-serve start --model ...` |

*（若无需启动多 Agent 搜索、希望在无大模型 API Key 条件下直接复现论文基准吞吐或一键部署 8 大场景优化引擎补丁，请跳转至下文独立章节 [**论文基准吞吐复现与场景优化引擎部署**](#论文基准吞吐复现与场景优化引擎部署)。）*

---

### 🤖 路线 1 —— AI Coding Agent 一键启动接口（推荐）

如果你正在使用 **Claude Code**、**Codex**、**Cursor**、**Antigravity** 或 **DeepSeek Harness**，直接把下面这段话发给它即可。Agent 会自动读取仓库根目录的 [`AGENTS.md`](./AGENTS.md) 并调用 `./redrsi-serve doctor --json` 完成探测与启动：

```text
请把 https://github.com/redai-studio/RedRSI-Serve.git 克隆到 ./redrsi-serve，阅读根目录的 AGENTS.md，并严格按协议执行一键启动：
1. 先跑 Step 0（0-GPU 单元测试 + `./redrsi-serve demo --once --lang zh`）验证控制面正常；
2. 跑 Step 1（`./redrsi-serve doctor --json --check-api`）自动探测本机 GPU/NPU、推理引擎和 `.redrsi.env`；
3. 若本机有卡且环境就绪，从 `--minimal-baseline` 启动 30 分钟限时自主优化；如缺少 `MODEL_PATH` 或 `OPENAI_API_KEY`，只向我询问缺失项；
4. 结束后读取 `runs/latest/shared_board.json`，返回结构化 JSON 验收结果。
```

---

### 🚀 路线 2 —— 在已有 GPU / NPU Pod 上启动实时自主优化（4 步走）

**开始前确认 Pod 满足 3 个条件：**
1. 已安装推理引擎：NVIDIA GPU Pod 已装 `sglang` 或 `vllm`，或华为昇腾 NPU Pod 已装 `vllm-ascend`；
2. 本机已有模型权重目录（含 `config.json` 与权重文件）；
3. 有一个 OpenAI 兼容的 `/v1/chat/completions` 大模型接口供优化 Agent 调用（公有云 API 或内网/本地服务均可）。

#### 第 1 步：克隆仓库并跑一遍环境自检（`doctor`）

```bash
git clone https://github.com/redai-studio/RedRSI-Serve.git redrsi-serve
cd redrsi-serve

# 一键检测 Python、GPU/NPU、引擎、API 配置、模型目录、磁盘空间，并直接打印下一步可执行命令：
./redrsi-serve doctor --model /path/to/your/local/model --lang zh
# （给脚本或 AI Agent 用时加 --json 输出结构化 JSON）
```

#### 第 2 步：配置优化 Agent 使用的大模型 API（`.redrsi.env`）

```bash
cp .redrsi.env.example .redrsi.env
cat > .redrsi.env << 'EOF'
OPENAI_BASE_URL="https://api.deepseek.com/v1"
OPENAI_API_KEY="sk-替换为你的真实API_KEY"
OPENAI_MODEL="deepseek-chat"
EOF

# 校验接口连通性（内网/本地地址会自动直连绕过 HTTP 代理）：
./redrsi-serve doctor --model /path/to/your/local/model --check-api --lang zh
```

#### 第 3 步：一行命令启动自主优化

默认 `--engine-src auto`（离线/内网无外网环境也可用）会自动把 Pod 内已安装的 `sglang` / `vllm` / `vllm-ascend` 源码快照成独立 Git 工作树放到 `./runs/<run-id>/engine`（**绝不修改全局 `site-packages`**），并自动注入三层热更新 Hook：

```bash
./redrsi-serve start \
  --model /path/to/your/local/model \
  --engine-src auto \
  --engine-kind auto \
  --minimal-baseline \
  --allow-cold-restart \
  --max-minutes 30 \
  --daemon
```

> **核心参数速查（按需微调）：**
> - `--engine-kind auto`：自动识别 `sglang` 或 `vllm`（如果容器里同时装了两个，CUDA `vLLM` / 昇腾 `vLLM-Ascend` 建议显式写 `--engine-kind vllm`）。
> - `--minimal-baseline`：从无调优的原生 `1.00×` 基线起步，方便直观看到端到端无损加速比一路爬升。
> - `--max-minutes 30`：基线锁定后运行 30 分钟自动优雅收尾（写 `0` 表示一直优化到接近 Roofline 或手动 `./redrsi-serve stop`）。
> - `--daemon`：后台守护运行，SSH 断开也不会中断优化（若在交互终端里想直接看看板，去掉 `--daemon` 即可）。
> - **可选：预先构建独立热更新目录**：若想先单独生成可编辑工作树，可执行 `./redrsi-serve prepare-engine --backend sglang --target ./workspace/sglang-hotswap`，再把 `--engine-src` 指向该目录。

#### 第 4 步：看进度、确认成功、蒸馏经验与停机

```bash
# 1) 交互式双语终端看板 TUI（按 [L] 切换中/英，按 [Q] 仅退出看板不停止后台优化）：
./redrsi-serve tui --lang zh

# 2) 非交互单帧快照（适合脚本巡检、无 TTY 远程终端或 AI 轮询）：
./redrsi-serve tui --once --lang zh

# 3) 网页可视化观测台（启动时已默认跑在 http://127.0.0.1:8899，除非传了 --no-web）：
./redrsi-serve web --port 8899 --lang zh

# 4) 运行外环轨迹审计与硬件作用域隔离的 Markdown 经验规则蒸馏（加 --llm-audit 可生成跨代工作流升级提案）：
./redrsi-serve evolve --run-dir runs/latest

# 5) 优雅停止后台优化守护进程、网页观测台及所有推理 Worker：
./redrsi-serve stop
```

**怎么确认已经跑通？（查看 `tail -f runs/latest/daemon.log` 的正常示例）：**
```text
[RedRSI-Serve] Baseline locked! 1069.6 tok/s (Full=44875ms, FastProbe=1412ms) | Roofline SOL=5980.0 tok/s
[RedRSI-Serve ...] [Trial #1 ACCEPTED] role=schedule mode=hot_sched (18.1s) -> 1245.0 tok/s (+16.40%)
[RedRSI-Serve ...] [Trial #2 ACCEPTED] role=kernel_attn mode=hot_code (22.9s) -> 1890.4 tok/s (+51.84%)
```

**产物保存在哪里（`runs/latest/` 文件速查）：**

| 路径 | 用途 |
| :--- | :--- |
| `runs/latest/shared_board.json` | 实时结构化账本（含 `status`、`baseline_tok_s`、`current_best_tok_s`、`accepted_ledger`、`rejected_count`、`gpu_lock`） |
| `runs/latest/daemon.log` | 控制面主日志、调度记录与每轮 Trial 采纳/回滚原因 |
| `runs/latest/engine-*.log` | 推理引擎启动、静态图捕获与 Worker 运行日志（启动失败优先看它） |
| `runs/latest/engine/` | 隔离后的引擎 Git 工作树，保存全部已验收的无损提交（`git diff` 即最终补丁） |
| `runs/latest/deliverable/` | 只要采纳过 $\ge 1$ 项优化，停机时会自动导出开箱即用的 `engine.patch` 与启动脚本包 |

---

### 常见问题速查

| 现象 | 排查与解决方法 |
| :--- | :--- |
| 报错 `Another RedRSI-Serve controller owns this pod's accelerators` | 先执行 `./redrsi-serve stop`，等待 3 秒后重新跑 `./redrsi-serve doctor --lang zh`。 |
| LLM API 报 `401` / 超时 / 代理失败 | 执行 `./redrsi-serve doctor --check-api --lang zh`，确认 `.redrsi.env` 里不是示例占位 Key。 |
| 引擎启动失败（看板显示 `stopped_error`） | 执行 `tail -n 80 runs/latest/engine-*.log`；vLLM 或昇腾环境确认传了 `--engine-kind vllm` 且显存充足。 |
| 离线 / 无外网内网集群 | 保持 `--engine-src auto`，直接快照本地已装引擎包，全程不需要访问 GitHub。 |

---

## 开源引擎目录（`engines/`）

所有引擎资产均位于 [**`engines/`**](./engines/README_zh.md) 目录下，严格仅包含 **公开版上游引擎起点 + 我们的无损 `*.patch` 补丁包 + 中英双语 `README.md` / `README_zh.md` 修改清单**：

### 1. 支持热更新的 RSI 定制基础引擎（[`engines/hotswap-runtime/`](./engines/hotswap-runtime/)）

| 基础引擎包 | 公开版上游引擎起点 | 相对公开版引擎的热更新二次开发内容 | 文档 |
| :--- | :--- | :--- | :---: |
| [`sglang-hotswap`](./engines/hotswap-runtime/sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`v0.4.6+`) | `ReqToTokenPool` 与 `GraphSharedOutput` 显存原地扩容、零拷贝 CUDA IPC `WeightCache` 与投机解码共存、全 Rank ZMQ 热更新 Hook | [EN](./engines/hotswap-runtime/sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/sglang-hotswap/README_zh.md) |
| [`vllm-hotswap`](./engines/hotswap-runtime/vllm-hotswap/) | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`v0.8.5+`) | Token 鉴权 `/orsi/control` 分布式控制路由、`RSIWorkerExtension` 幂等 `@CustomOp` 原地重绑定与 `CUDAGraphWrapper` 重捕获 | [EN](./engines/hotswap-runtime/vllm-hotswap/README.md) · [中文](./engines/hotswap-runtime/vllm-hotswap/README_zh.md) |
| [`vllm-ascend-hotswap`](./engines/hotswap-runtime/vllm-ascend-hotswap/) | [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend) (`v0.8.5rc1+`) | 昇腾 `ACLGraphWrapper` 全局图内存池安全重建（`torch_npu`）、Triton-Ascend 热替换、CANN `StaticKernel` 持久化缓存 | [EN](./engines/hotswap-runtime/vllm-ascend-hotswap/README.md) · [中文](./engines/hotswap-runtime/vllm-ascend-hotswap/README_zh.md) |
| [`ppu-sglang-hotswap`](./engines/hotswap-runtime/ppu-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PPU 分支（CUDA 兼容层、`xpu_graph`） | 平头哥 `PPU-ZW810E` 经 SGLang 接入：原地显存扩容与图重捕获（`vendor=ppu`、`ppu-smi` 识别）、全 Rank ZMQ 热更新钩子 | [EN](./engines/hotswap-runtime/ppu-sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/ppu-sglang-hotswap/README_zh.md) |
| [`kunlun-sglang-hotswap`](./engines/hotswap-runtime/kunlun-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) + `sglang-kunlun`（`torch_xmlir`、`BKCL`） | 昆仑芯 `P800` XPU 经 SGLang 接入：启动期 `XMLIR` 静态解码图原地保护、链式 OOT `sitecustomize` 钩子、`xpu-smi` 与 `xcudart` 环境自动净化 | [EN](./engines/hotswap-runtime/kunlun-sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/kunlun-sglang-hotswap/README_zh.md) |

### 2. 技术报告全场景无损优化引擎发布包（[`engines/releases/`](./engines/releases/)）

| 场景优化引擎包 | 公开版引擎起点 | 硬件集群与模型 | 实测无损加速效果 | 文档 |
| :--- | :--- | :--- | :--- | :---: |
| [`vllm-ascend-16xAscend950DT-Qwen-VL`](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/) | `vLLM-Ascend` (`v0.32.0rc` / `v0.34.0rc1`) | 16× Ascend 950DT · `Qwen-VL` | **`0.50 → 9.60 QPS`（`19.2×` 总加速 / 专家 `3.0×`）** & Batch **`1.46×`** | [EN](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md) · [中文](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md) |
| [`sglang-8xH800-Qwen-27B`](./engines/releases/sglang-8xH800-Qwen-27B/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-27B` | 在线 **`4.73×`**（`1069.6 → 5059.3 tok/s`） | [EN](./engines/releases/sglang-8xH800-Qwen-27B/README.md) · [中文](./engines/releases/sglang-8xH800-Qwen-27B/README_zh.md) |
| [`vllm-ascend-16xAscend910C-DS-V4.1`](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/) | `vLLM-Ascend` (`v0.8.5rc1`) | 16× Ascend 910C · `DS-V4.1` | 受控在线 **`2.69×`**（24h 长程 `3.01×`）/ 高并发 Batch **`4.46×`** | [EN](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README.md) · [中文](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README_zh.md) |
| [`sglang-8xGPU-HM-DS-V4.1`](./engines/releases/sglang-8xGPU-HM-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× GPU-HM · `DS-V4.1` | 高并发 Batch **`4.10×`** / 长程演化 **`2.43×`** (`476`轮) | [EN](./engines/releases/sglang-8xGPU-HM-DS-V4.1/README.md) · [中文](./engines/releases/sglang-8xGPU-HM-DS-V4.1/README_zh.md) |
| [`sglang-8xH800-Qwen-Next`](./engines/releases/sglang-8xH800-Qwen-Next/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-Next` | 在线 **`1.91×`** / 高并发 Batch **`1.79×`** | [EN](./engines/releases/sglang-8xH800-Qwen-Next/README.md) · [中文](./engines/releases/sglang-8xH800-Qwen-Next/README_zh.md) |
| [`sglang-8xH20-DS-V4.1`](./engines/releases/sglang-8xH20-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H20 · `DS-V4.1` | 在线 **`1.27×`** / 高并发 Batch **`2.03×`** (`282`轮) | [EN](./engines/releases/sglang-8xH20-DS-V4.1/README.md) · [中文](./engines/releases/sglang-8xH20-DS-V4.1/README_zh.md) |
| [`sglang-4xH20-Hy4-Flash`](./engines/releases/sglang-4xH20-Hy4-Flash/) | `SGLang` (`baa9befa3815`) | 4× NVIDIA H20 · `Hy4-Flash` | 在线 **`1.32×`** / 高并发 Batch **`1.44×`** | [EN](./engines/releases/sglang-4xH20-Hy4-Flash/README.md) · [中文](./engines/releases/sglang-4xH20-Hy4-Flash/README_zh.md) |
| [`vllm-8xH800-Qwen-27B`](./engines/releases/vllm-8xH800-Qwen-27B/) | `vLLM` (`v0.8.5`) | 8× NVIDIA H800 · `Qwen-27B` | 在线 **`1.31×`**（基线方法均停滞于 `1.00×`） | [EN](./engines/releases/vllm-8xH800-Qwen-27B/README.md) · [中文](./engines/releases/vllm-8xH800-Qwen-27B/README_zh.md) |

---

## 实验结果（与技术报告严格一致）

### 1. 受控在线服务主表对比（`Direct-Goal` vs. `Sequential` vs. `RedRSI-Serve`）

所有方法均使用完全相同的冻结内环模型（`DeepSeek`），从同一公开版开箱原生引擎基线（`1.00×`）出发进行零跨方法信息与运行时泄漏受控对比：

| 集群与模型 | 基础引擎 | 对比方法 | 基线吞吐 (tok/s) | 优化后吞吐 (tok/s) | 无损加速比 | 中位时延 (s) | 探索轮次 | 设备有效繁忙率 |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **8× H800 (`Qwen-27B`)** | `SGLang (v0.5.22)` | Direct-Goal | 1083.4 | 2501.0 | `2.31×` | 19.65 | 3 | 4.6% |
| | | Sequential | 1078.1 | 4150.7 | `3.85×` | 11.45 | 9 | 24.8% |
| | | **RedRSI-Serve** | **1069.6** | **5059.3** | **`4.73×`** | **4.86** | **36** | **38.8%** |
| **8× H800 (`Qwen-27B`)** | `vLLM (v0.34.0)` | Direct-Goal | 1002.9 | 1002.9 | `1.00×` | 11.35 | 1 | 0.0% |
| | | Sequential | 1003.0 | 1003.0 | `1.00×` | 11.33 | 10 | 4.4% |
| | | **RedRSI-Serve** | **991.1** | **1294.7** | **`1.31×`** | **8.04** | **30** | **17.1%** |
| **16× Ascend 910C (`DS-V4.1`)** | `vLLM-Ascend (v0.32.0rc1)` | Direct-Goal | 78.9 | 78.9 | `1.00×` | 49.80 | 3 | 2.1% |
| | | Sequential | 76.9 | 168.2 | `2.19×` | 27.30 | 11 | 17.1% |
| | | **RedRSI-Serve** | **85.1** | **228.8** | **`2.69×`** | **27.08** | **59** | **46.8%** |
| **8× H800 (`Qwen-Next`)** | `SGLang (v0.5.22)` | Direct-Goal | 1454.1 | 1919.1 | `1.32×` | 4.27 | 3 | 6.0% |
| | | Sequential | 1444.0 | 2516.2 | `1.74×` | 2.97 | 13 | 31.7% |
| | | **RedRSI-Serve** | **1436.6** | **2742.9** | **`1.91×`** | **2.84** | **96** | **96.3%** |
| **4× H20 (`Hy4-Flash`)** | `SGLang (v0.5.22)` | Direct-Goal | 718.1 | 718.1 | `1.00×` | 16.92 | 1 | 0.0% |
| | | Sequential | 718.1 | 826.0 | `1.15×` | 13.45 | 10 | 21.4% |
| | | **RedRSI-Serve** | **717.8** | **949.2** | **`1.32×`** | **11.52** | **64** | **31.5%** |
| **8× H20 (`DS-V4.1`)** | `SGLang (v0.5.22)` | Direct-Goal | 710.6 | 710.6 | `1.00×` | 16.40 | 3 | 4.8% |
| | | Sequential | 710.6 | 724.3 | `1.02×` | 15.88 | 9 | 22.8% |
| | | **RedRSI-Serve** | **709.5** | **898.6** | **`1.27×`** | **11.62** | **84** | **70.3%** |

*（注：将 `16× Ascend 910C (DS-V4.1)` 从 5 小时受控预算延长至 24 小时 / 271 轮长程演化后，无损吞吐进一步提升至 `256.3 tok/s`，达 `3.01×`。）*

<p align="center">
  <img src="./assets/figures/fig_convergence_6scenarios.png" width="100%" alt="6 个异构在线服务场景下的受控收敛轨迹对比" />
</p>

### 2. 高并发 Batch 吞吐泛化与三层热更新耗时拆解

| 集群 | 模型 | 基础引擎 | 基线吞吐 (tok/s) | 优化后吞吐 (tok/s) | 无损加速比 | 设备繁忙率 | 端到端精度误差 ($\overline{\Delta p}$) |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| **16× Ascend 910C** | `DS-V4.1` | `vLLM-Ascend` | 96.3 | **429.7** | **`4.46×`** | 45.0% | `0.0149` (通过) |
| **8× GPU-HM** | `DS-V4.1` | `SGLang` | 1125.9 | **4605.9** | **`4.10×`** | 68.4% | **`0.0000`** |
| **8× NVIDIA H20** | `DS-V4.1` | `SGLang` | 504.3 | **1026.1** | **`2.03×`** | 61.2% | **`0.0000`** |
| **8× NVIDIA H800** | `Qwen-Next` | `SGLang` | 1245.0 | **2229.6** | **`1.79×`** | 49.0% | **`0.0000`** |
| **16× Ascend 950DT** | `Qwen-VL` | `vLLM-Ascend` | 1612.1 | **2353.4** | **`1.46×`** | 62.9% | **`0.0000`** |
| **4× NVIDIA H20** | `Hy4-Flash` | `SGLang` | 594.9 | **854.4** | **`1.44×`** | 37.2% | **`0.0000`** |

<p align="center">
  <img src="./assets/figures/fig_hotswap_breakdown.png" width="92%" alt="验证层级延迟对比与单轮实测壁钟耗时拆解" />
</p>

### 3. `16× Ascend 950DT` 从零起步长程无损进化（`0.50 → 9.60 QPS`，`19.2×`）

在 `16× Ascend 950DT` 多机集群承载 `Qwen-VL` 多模态 Agent 真实流量（平均 `~40K` 输入上下文、原生满分辨率视觉特征零剪枝）场景下，RedRSI-Serve 从 `0.50 QPS` 起步，跨越 5 个阶段自主合成并验收 **23 项无损优化**，最终达到 **`9.60 QPS`（`19.2×` 总加速，超越人类专家基线 `3.20 QPS` 达 `3.0×`）**，同时满足全部 4 项尾延迟 SLO 且 `>2,000` 题线上准确率 `100%` 无损通过（[查看开源引擎包](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md)）：

<p align="center">
  <img src="./assets/figures/fig_950dt_long_horizon.png" width="100%" alt="16xAscend 950DT Qwen-VL 五阶段长程无损优化轨迹：0.50 -> 9.60 QPS (19.2x)" />
</p>

### 4. 外环工作流跨代元进化（`Exp 1 → Exp 9`）与硬件作用域经验库消融

<p align="center">
  <img src="./assets/figures/fig_workflow_meta_evolution.png" width="96%" alt="外环工作流跨代元进化 (Exp 1 -> Exp 9) 与硬件作用域 Markdown 经验库消融" />
</p>

---

## 论文基准吞吐复现与场景优化引擎部署

如果不需要运行多 Agent 搜索循环、希望在**无需大模型 API Key** 的条件下直接复现技术报告中的场景吞吐加速比，或一键部署已验收的优化引擎补丁，可使用 [`engines/run_3way_ablation.py`](./engines/run_3way_ablation.py) 与 [`engines/verify_lossless.py`](./engines/verify_lossless.py)。

`run_3way_ablation.py` 会按场景自动加载与论文一致的 `(requests, concurrency, input_tokens, output_tokens)` 压测预设参数，在相同并发请求下依次评测三组受控配置，并自动执行 `temperature=0.0` 黄金输出无损精度比对：
1. **`minimal`（`T0`）**：开箱最简可运行部署参数 + 未打补丁原生引擎；
2. **`vanilla-engine`（`T1`）**：统一最优部署参数 + 未打补丁原生引擎；
3. **`full`（`T2`）**：统一最优部署参数 + RedRSI-Serve 无损补丁引擎（`engine.patch`）。

```bash
# 1) 查看全部 8 个场景包及其自动匹配的压测参数与复现模式：
python3 engines/run_3way_ablation.py --list

# 2) 在匹配卡型 Pod 上一键跑三路受控吞吐与无损精度复现（无需大模型 API Key）：
python3 engines/run_3way_ablation.py \
  --scenario sglang-8xH800-Qwen-27B \
  --model-path /path/to/your/Qwen-27B \
  --output-json runs/ablation_result.json

# 3) 若只想直接安装并启动某场景的优化引擎对外提供服务（不跑三路消融）：
cd engines/releases/sglang-8xH800-Qwen-27B
bash install_engine.sh
MODEL_PATH=/path/to/your/Qwen-27B bash start_server.sh
```

| 场景发布包 | 自动匹配的压测负载 (`请求数 / 并发 / 输入 / 输出`) | 复现验证模式 | 技术报告对应加速结果 |
| :--- | :---: | :---: | :--- |
| `sglang-8xH800-Qwen-27B` | `48 / 48 / 3840 / 192` | 受控吞吐复现 | 在线 **`4.73×`**（`1069.6 → 5059.3 tok/s`） |
| `vllm-8xH800-Qwen-27B` | `48 / 48 / 3840 / 192` | 受控吞吐复现 | 在线 **`1.31×`**（`991.1 → 1294.7 tok/s`） |
| `sglang-8xH800-Qwen-Next` | `48 / 48 / 3840 / 192` | 受控吞吐复现 | 在线 **`1.91×`** / Batch **`1.79×`** |
| `sglang-4xH20-Hy4-Flash` | `48 / 48 / 3840 / 192` | 受控吞吐复现 | 在线 **`1.32×`** / Batch **`1.44×`** |
| `sglang-8xH20-DS-V4.1` | `48 / 48 / 3840 / 192` | 受控吞吐复现 | 在线 **`1.27×`** / Batch **`2.03×`** |
| `sglang-8xGPU-HM-DS-V4.1` | `128 / 128 / 3840 / 256` | 受控吞吐复现 | 高并发 Batch **`4.10×`**（`1125.9 → 4605.9 tok/s`） |
| `vllm-ascend-16xAscend910C-DS-V4.1` | `48 / 32 / 3840 / 192` | 受控吞吐复现 | 在线 **`2.69×`**（24h `3.01×`）/ Batch **`4.46×`** |
| `vllm-ascend-16xAscend950DT-Qwen-VL` | `16 / 8 / 16384 / 256` | 长上下文合成负载 | 在线 **`0.50 → 9.60 QPS`（`19.2×`）** / Batch **`1.46×`** |

*（注：`16× Ascend 950DT` 的 `0.50 → 9.60 QPS`（`19.2×`）长程演化结果基于 4 机 16 卡 `12P:4D` 分离式多模态集群评测（平均 `~40K` 上下文、原生满分辨率视觉输入），`run_3way_ablation.py` 默认使用单池长上下文合成负载对引擎补丁进行独立功能与吞吐验证。）*

---

## 单元测试与无 GPU 看板预览

```bash
# 运行 0-GPU 全套单元测试（零第三方 pip 依赖）：
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 在任意无 GPU 笔记本上预览双语终端看板与本地网页观测台：
./redrsi-serve demo --once --lang zh
./redrsi-serve demo --lang zh --web --web-port 8899
```

---

## 技术报告与论文引用

- **arXiv 论文发布（`2026-12-11`）**：[**arXiv:2612.18163**](https://arxiv.org/abs/2612.18163) · [**arXiv PDF**](https://arxiv.org/pdf/2612.18163)
- **完整版技术报告（仓库内 PDF）**：[**`docs/RedRSI-Serve_Technical_Report.pdf`**](./docs/RedRSI-Serve_Technical_Report.pdf)
- **技术报告摘要与章节代码映射导读**：[**`docs/technical_report/`**](./docs/technical_report/README_zh.md)

```bibtex
@misc{redrsi_serve2026,
  title         = {RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving},
  author        = {Juntong Wu and Junyi Chen and Yifei Liu and Rongqian Wang and Xuwei Li and Hao Zeng and Junbin Pan and Siqi Fan and Minghao Li and Liujie Zhang and Xianwei Zhao and Weihang Chen},
  year          = {2026},
  eprint        = {2612.18163},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.18163}
}
```

## 开源协议与第三方分发合规说明

本项目基于 [**Apache License 2.0**](./LICENSE) 协议开源（归属声明与完整合规指引详见 [`NOTICE`](./NOTICE) 与 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)）。

### 1. 本源码仓库的开源内容边界
- **核心控制面（`redrsi_serve/*`）**：100% 自研源码，仅依赖 Python（$\ge 3.9$）标准库（`pyproject.toml` 核心必选第三方依赖为空）。本仓库**不捆绑、不分发**任何第三方二进制包、容器镜像层、硬件厂商闭源 SDK（`CUDA` / `CANN`）或预训练模型权重。
- **引擎补丁包（`engines/**/*.patch`）**：针对公开版 `Apache-2.0` 上游引擎（`SGLang`、`vLLM`、`vLLM-Ascend`）的纯文本差异补丁，已严格按照 `Apache-2.0` 第 4 条完整保留全部上游 `Copyright` / `SPDX` 声明、文件修改标记与 [`NOTICE`](./NOTICE) 归属说明。

### 2. 下游容器镜像、离线 SDK 包与客户侧私有化部署合规提示
仅在自有集群内部运行或对外提供在线 API 服务通常不构成软件分发；但**一旦向外部客户交付打包好的 Docker 容器镜像、离线 SDK 一体包或进行客户侧私有化部署**，即构成对所打包运行时环境组件的对外分发，需履行对应的随附义务（详见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)）：
1. **宽松开源推理引擎栈（`SGLang`、`vLLM`、`vLLM-Ascend`、`FlashInfer`、`Mooncake`、`Transformers` — `Apache-2.0`；`Triton`、`TileLang`、`FastAPI` — `MIT`；`PyTorch`、`CUTLASS` — `BSD-3-Clause`）**：在交付镜像（如 `/THIRD_PARTY_LICENSES/`）或 SDK 文档中随附上述开源协议全文、上游 `COPYRIGHT` / `NOTICE` 文件及补丁修改声明。
2. **动态通信库与 Linux 基础镜像层（`PyZMQ` / `libzmq` — `MPL-2.0` / `BSD` / `LGPL`；Linux 系统组件 — `LGPL` / `GPL`）**：保持 `libzmq` 为 `.so` 动态链接（不静态编译进闭源二进制，若修改 `libzmq` 自身文件需按 `MPL-2.0` 开放对应文件修改）；交付包含 Linux 基础系统的容器镜像时建议随附镜像 SBOM 清单并保留按需提供基础系统上游源码包的能力。
3. **硬件厂商专有 SDK 红线（`NVIDIA CUDA / NCCL` 与 `华为昇腾 CANN`）**：
   - *NVIDIA CUDA*：仅可随镜像分发 NVIDIA CUDA EULA *Attachment A* 白名单允许的运行时动态库，或基于官方 `nvcr.io/nvidia/cuda` 容器构建并保留 NVIDIA 许可声明。
   - *华为昇腾 CANN*：虽然 `vllm-ascend` 与 `torch_npu` 为开源协议（`Apache-2.0` / `BSD-3-Clause`），但底层 `Ascend-cann-toolkit` / `cann-kernels` 驱动与算子包属于华为专有软件；**未经厂商授权不得将闭源 CANN 安装包二次打包分发给外部第三方客户**，私有化部署时应由客户侧宿主机合规安装或挂载正版 CANN 环境。
4. **预训练模型权重**：若私有化交付中包含模型权重文件，需单独核验对应权重的许可证（例如向下游客户穿透传递 *DeepSeek Model License* 的可接受使用限制条款，或核对特定模型权重的商业授权门槛）。
