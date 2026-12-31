<div align="center">

# <a href="https://github.com/redai-studio/RedRSI-Serve"><img src="./assets/rednote_icon.png" alt="RedNote" width="36" height="36" align="absmiddle" /></a> RedRSI-Serve

**A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving**

[![Project Page](https://img.shields.io/badge/Project_Page-Live_Observatory-fe2345.svg)](https://redai-studio.github.io/RedRSI-Serve/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.18163-b31b1b.svg)](https://arxiv.org/abs/2612.18163)
[![Technical Report PDF](https://img.shields.io/badge/Technical_Report-PDF-a61c2b.svg)](./docs/RedRSI-Serve_Technical_Report.pdf)
[![Open-Source Engines](https://img.shields.io/badge/Engines-HotSwap_%2B_8_Scenario_Releases-1e3a8a.svg)](./engines/README.md)
[![Zero Mandatory Pip Deps](https://img.shields.io/badge/Core_Dependencies-Zero_External_Packages-0f766e.svg)](./pyproject.toml)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](./pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

[**English**](./README.md) · [**中文文档**](./README_zh.md) · [**🌐 Project Page & Live Stream**](https://redai-studio.github.io/RedRSI-Serve/) · [**📝 arXiv (2612.18163)**](https://arxiv.org/abs/2612.18163) · [**📄 Technical Report (PDF)**](./docs/RedRSI-Serve_Technical_Report.pdf) · [**Report Guide (`docs/technical_report/`)**](./docs/technical_report/README.md) · [**🤖 AI One-Click Guide (`AGENTS.md`)**](./AGENTS.md) · [**Open-Source Engines (`engines/`)**](./engines/README.md)

<img src="./assets/figures/fig_teaser_overview.png" width="100%" alt="RedRSI-Serve Overview: Optimization Velocity, Controlled 3-Arm Speedups, and Long-Horizon Ceilings" />

</div>

---

## 🔥 What's New

- **`[2026-12-22]`** ⚡ **Pre-Accelerated Hot-Swap Engine Base (`v1.2`):** Upgraded all [5 RSI hot-swap base engines](./engines/README.md) (`kunlun-sglang-hotswap`, `sglang-hotswap`, `vllm-hotswap`, `vllm-ascend-hotswap`, `ppu-sglang-hotswap`) with AST-verified Day-0 lossless optimizations—unlocking Kunlun `P800` XPU Static Decode Graphs, C++ `kunlun_ops` GDN/Norm/MoE bridges, BF16 XBLAS QSA, smart `TP×DP` multi-replica defaults, and zero-overhead SGLang/vLLM fast-paths out of the box (pass `--minimal-baseline` for stock `1.00×` ablations).
- **`[2026-12-22]`** 🧩 **Expanded Domestic Accelerator Support (`v1.1`):** Added first-class hot-swap & auto-detection support for **Kunlunxin `P800` XPU** ([`kunlun-sglang-hotswap`](./engines/hotswap-runtime/kunlun-sglang-hotswap/), [#7](https://github.com/redai-studio/RedRSI-Serve/issues/7)) and **Alibaba Pingtouge `PPU-ZW810E`** ([`ppu-sglang-hotswap`](./engines/hotswap-runtime/ppu-sglang-hotswap/), [#9](https://github.com/redai-studio/RedRSI-Serve/pull/9)), plus hot-swap call-counter & cold-boot reliability fixes ([#6](https://github.com/redai-studio/RedRSI-Serve/issues/6)).
- **`[2026-12-15]`** 🌐 **Interactive Project Website & Live Observatory:** Launched the bilingual [Project Page & 8-Stream Trajectory Observatory](https://redai-studio.github.io/RedRSI-Serve/) with step-by-step quick-start guides.
- **`[2026-12-11]`** 📄 **Technical Report Released on arXiv:** [*RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving*](https://arxiv.org/abs/2612.18163).
- **`[2026-12-11]`** 🚀 **RedRSI-Serve `v1.0` Open-Sourced:** Released the multi-agent RSI control plane, three-tier hot-swap runtimes (`SGLang`, `vLLM`, `vLLM-Ascend`), and [8 lossless scenario engine packages](./engines/README.md).

---

## Overview

**RedRSI-Serve** is an end-to-end **Infrastructure Recursive Self-Improvement (Infra RSI)** system for production LLM and multimodal VLM inference serving across heterogeneous GPU and NPU clusters (**SGLang**, **vLLM**, and **vLLM-Ascend**). Without modifying pretrained model weights or sacrificing numerical fidelity, RedRSI-Serve pairs a **dual-loop self-evolving multi-agent workflow architecture** with a **co-designed RSI serving runtime**:

- **100% Crash-Free Lossless Execution & `1.5×–3.9×` (`2.5×` avg.) Active Accelerator Utilization**: Delivers up to **`5.8×` faster convergence** than sequential loops, up to **`4.73×`** controlled online serving speedup, and **`4.46×`** batch throughput speedup starting from identical out-of-the-box base engines (`1.00×`) across NVIDIA Hopper (`H800`, `H20`), high-memory GPU nodes (`GPU-HM`), and Huawei Ascend NPUs (`Ascend 910C`, `Ascend 950DT`).
- **`19.2×` From-Scratch Long-Horizon Lossless Evolution (`0.50 → 9.60 QPS`, `3.0×` vs. Human Expert)** on `16× Ascend 950DT` (`Qwen-VL` multimodal agent serving) across 160 rounds and 23 accepted milestones under all four strict latency SLOs.
- **`-90%` Verification Latency & `7.9×` Faster Per-Trial Turnaround** (`188.3s → 23.9s`) via multi-tier in-place hot-updates (`Tier-1` ~1s policy refresh, `Tier-2` ~10s code & graph swap) and `Tier-3` (~30s) zero-disk-I/O IPC weight & compiled-graph caching.
- **Open-Source Engines Included ([`engines/`](./engines/README.md))**: Ships both **RSI-Adapted Hot-Swap Base Engines** (`SGLang`, `vLLM`, `vLLM-Ascend`) and **8 Per-Scenario Lossless Optimized Engine Releases** (`public upstream base + engine.patch + bilingual changelogs`).

---

## Architecture Overview

<p align="center">
  <img src="./assets/figures/fig_system_architecture.png" width="100%" alt="Overall System Pipeline and Dual-Loop Workflow Self-Evolution of RedRSI-Serve" />
</p>

As shown above, **RedRSI-Serve** coordinates four tightly coupled subsystems alongside dual-loop workflow self-evolution:

1. **Multi-Agent Workflow Pool (Dual-Loop Self-Evolution)**:
   - *Inner Execution Loop*: Concurrent domain-specialized solver agents (Operator Kernel, Graph & Speculative Decoding, Request Scheduling, Model Layer, and Collective Communication specialists) execute customizable workflows in parallel, dynamically spawning (`+`) emerging bottleneck roles and pruning (`-`) saturated ones as live hardware bottlenecks shift.
   - *Outer Meta-Evolution Loop*: Frontier auditor models analyze cross-run trajectories to co-evolve active agent selection, per-agent workflow stages, and prerequisite-tagged hardware-scoped Markdown experience memory (`./redrsi-serve evolve`) under strict monotonic Pareto rollback.
2. **Zero-Trust Modification Sandbox & Async CPU Compile**:
   - Confines all edits strictly inside legitimate serving-engine layers while write-protecting model checkpoints, traffic harnesses, and golden references; overlaps CPU AST validation and native kernel compilation behind active accelerator runs; and enforces a two-level **End-to-End Lossless Fidelity Gate ($\overline{\Delta p}$)** (`0.0000` bit-exact for host/scheduler/routing edits; hardware noise-floor bounded $\overline{\Delta p} \le \varepsilon_{\text{cal}}$ for low-precision kernels).
3. **Duration-Aware Verification Task Scheduler**:
   - Eliminates mutual CPU–accelerator waiting bubbles across heterogeneous trial durations via Shortest-Job-First (SJF) scheduling with linear aging—prioritizing rapid `Tier-1`/`Tier-2` hot evaluations ahead of `Tier-3` topology reboots without starvation.
4. **RSI-Adapted Serving Engine (`Tier-1 / Tier-2 / Tier-3` Hot-Swap & Resident Cache)**:

<p align="center">
  <img src="./assets/figures/fig_hotswap_runtime.png" width="94%" alt="RSI-Adapted Serving Engine: Fast Multi-Tier Candidate Verification & Resident Cache" />
</p>

---

## Quick Start

For long closed-loop RunSpec trials, see [candidate deadlines and adaptive repeats](docs/benchmark_policy.md) (Chinese). Both options are off by default.

Candidate verification order uses a shadow-only [candidate priority policy](docs/CANDIDATE_PRIORITY.md) by default (`--priority-mode shadow`); it records what the ranking would prefer without changing scheduling or any gate. Use `--priority-mode off` to disable that bookkeeping.

RedRSI-Serve's control plane, scheduler, Terminal TUI, and Web Observatory require **zero third-party `pip` packages** (100% Python $\ge 3.9$ standard library) and auto-detect your pod's installed serving Python (`/opt/sglang/bin/python`, `/opt/vllm/bin/python`, Ascend CANN Python, or `python3`).

| Startup Path | Target Environment | LLM API Key? | Entry Command |
| :--- | :---: | :---: | :--- |
| **Path 1: 🤖 One-Click via AI Coding Agent** *(Recommended)* | GPU / NPU Pod (or 0-GPU preflight) | Yes (for live RSI) | Paste the prompt below → runs [`AGENTS.md`](./AGENTS.md) + `./redrsi-serve doctor --json` |
| **Path 2: 🚀 Run Live Autonomous RSI via CLI** | GPU / NPU Pod (`sglang` / `vllm` / `vllm-ascend`) | Yes (`.redrsi.env`) | `./redrsi-serve doctor` → `./redrsi-serve start --model ...` |

*(Looking to reproduce the published paper speedups or deploy a pre-optimized scenario patch directly without an LLM API key? Jump to [**Reproducing Paper Benchmarks & Deploying Scenario Engines**](#reproducing-paper-benchmarks--deploying-scenario-engines).)*

---

### 🤖 Path 1 — One-Click Startup for AI Coding Agents

Have **Claude Code**, **Codex**, **Cursor**, **Antigravity**, or **DeepSeek Harness** open on your GPU/NPU pod (or laptop)? Paste this single prompt — the agent will automatically follow [`AGENTS.md`](./AGENTS.md) and probe your environment via `./redrsi-serve doctor --json`:

```text
Clone https://github.com/redai-studio/RedRSI-Serve.git into ./redrsi-serve, read AGENTS.md, and execute the reproduction protocol:
1. Run Step 0 (0-GPU unit tests + `./redrsi-serve demo --once`).
2. Run Step 1 (`./redrsi-serve doctor --json --check-api`) to detect local GPUs/NPUs, serving engine, and `.redrsi.env`.
3. If GPUs/NPUs are available and ready, run a 30-minute live RSI session from `--minimal-baseline`; if any input (such as MODEL_PATH or OPENAI_API_KEY) is missing, ask me only for the missing fields.
4. Return the structured JSON verdict from `runs/latest/shared_board.json`.
```

---

### 🚀 Path 2 — Run Live Autonomous RSI on an Existing GPU / NPU Pod (4 Steps)

**Prerequisites on the target pod:**
- NVIDIA GPU (`sglang` or `vllm` pre-installed) or Huawei Ascend NPU (`vllm-ascend` pre-installed).
- A local model checkpoint directory (containing `config.json` and weights).
- Any OpenAI-compatible `/v1/chat/completions` LLM endpoint for the solver agents (cloud API or private/local server).

#### Step 1: Clone & Run Environment Preflight (`doctor`)

```bash
git clone https://github.com/redai-studio/RedRSI-Serve.git redrsi-serve
cd redrsi-serve

# Checks Python, GPU/NPU, installed engine, .redrsi.env, model dir, disk space, and prints exact next commands:
./redrsi-serve doctor --model /path/to/your/local/model
# Add --json for machine-readable output, or --lang zh for Chinese checklist.
```

#### Step 2: Configure the Solver LLM API (`.redrsi.env`)

```bash
cp .redrsi.env.example .redrsi.env
cat > .redrsi.env << 'EOF'
OPENAI_BASE_URL="https://api.deepseek.com/v1"
OPENAI_API_KEY="sk-your-real-api-key"
OPENAI_MODEL="deepseek-chat"
EOF

# Verify endpoint reachability (private/local endpoints bypass HTTP proxies automatically):
./redrsi-serve doctor --model /path/to/your/local/model --check-api
```

#### Step 3: Start Autonomous Optimization (One Command)

`--engine-src auto` (default, works offline/air-gapped) snapshots the pod's installed `sglang` / `vllm` / `vllm-ascend` package into an isolated git worktree under `./runs/<run-id>/engine` (**global `site-packages` is never modified**) and injects RedRSI-Serve's hot-swap hooks automatically:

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

> **What these flags mean (and common adjustments):**
> - `--engine-kind auto`: Auto-detects `sglang` or `vllm` (set `--engine-kind vllm` explicitly on CUDA `vLLM` or Huawei Ascend `vLLM-Ascend` pods if both are installed).
> - `--minimal-baseline`: Starts from the un-tuned `1.00×` out-of-the-box engine so you can watch end-to-end speedup climb cleanly.
> - `--max-minutes 30`: Bounded 30-minute run after baseline lock (`0` = run until Roofline convergence or manual `./redrsi-serve stop`).
> - `--daemon`: Runs detached in background so SSH disconnects never abort optimization (omit `--daemon` in an interactive terminal to attach the live TUI right away).
> - **Optional standalone engine worktree**: If you prefer preparing a reusable hot-swap checkout first, run `./redrsi-serve prepare-engine --backend sglang --target ./workspace/sglang-hotswap` and pass `--engine-src ./workspace/sglang-hotswap`.

#### Step 4: Monitor Progress, Confirm Success, Evolve & Stop

```bash
# Live interactive Terminal TUI ([L] toggles EN/中文, [Q] detaches without stopping):
./redrsi-serve tui

# Headless one-frame snapshot (ideal for scripts or non-TTY shells):
./redrsi-serve tui --once

# Bilingual Web Observatory (auto-started on http://127.0.0.1:8899 unless --no-web):
./redrsi-serve web --port 8899

# Run Outer-Loop trajectory audit & distill hardware-scoped Markdown rules (add --llm-audit for LLM synthesis):
./redrsi-serve evolve --run-dir runs/latest

# Gracefully stop daemon, Web Observatory, and serving workers:
./redrsi-serve stop
```

**What healthy output looks like (`tail -f runs/latest/daemon.log`):**
```text
[RedRSI-Serve] Baseline locked! 1069.6 tok/s (Full=44875ms, FastProbe=1412ms) | Roofline SOL=5980.0 tok/s
[RedRSI-Serve ...] [Trial #1 ACCEPTED] role=schedule mode=hot_sched (18.1s) -> 1245.0 tok/s (+16.40%)
[RedRSI-Serve ...] [Trial #2 ACCEPTED] role=kernel_attn mode=hot_code (22.9s) -> 1890.4 tok/s (+51.84%)
```

**Where artifacts are saved (`runs/latest/`):**

| Path | Contents |
| :--- | :--- |
| `runs/latest/shared_board.json` | Live structured ledger (`status`, `baseline_tok_s`, `current_best_tok_s`, `accepted_ledger`, `rejected_count`, `gpu_lock`) |
| `runs/latest/daemon.log` | Controller, scheduler, and trial accept/reject log |
| `runs/latest/engine-*.log` | Serving engine startup, CUDA/ACL graph capture, and worker logs |
| `runs/latest/engine/` | Isolated git worktree holding all accepted lossless engine commits (`git diff` gives your patch) |
| `runs/latest/deliverable/` | Auto-exported out-of-the-box patch & launch bundle written on clean shutdown when $\ge 1$ trial is accepted |

---

### Quick Troubleshooting

| Issue | Check / Fix |
| :--- | :--- |
| `Another RedRSI-Serve controller owns this pod's accelerators` | Run `./redrsi-serve stop`, wait 3 seconds, and re-run `./redrsi-serve doctor`. |
| LLM API errors / `401` / proxy timeout | Run `./redrsi-serve doctor --check-api` and verify `.redrsi.env` has a real key (not the example placeholder). |
| Serving worker fails to boot (`status: stopped_error`) | Inspect `tail -n 80 runs/latest/engine-*.log`; confirm `--engine-kind vllm` on vLLM / Ascend pods and sufficient HBM. |
| Offline / air-gapped cluster | Keep `--engine-src auto` — no GitHub access is required to snapshot the installed engine package. |

---

## Open-Source Engines (`engines/`)

All engine artifacts live under [**`engines/`**](./engines/README.md) and strictly follow a **public upstream starting point + clean open-source `*.patch` + bilingual `README.md` / `README_zh.md`** structure:

### 1. RSI-Adapted Hot-Swap Base Engines ([`engines/hotswap-runtime/`](./engines/hotswap-runtime/))

| Engine Package | Public Upstream Base | RSI Hot-Swap & Resident Cache Adaptations | Docs |
| :--- | :--- | :--- | :---: |
| [`sglang-hotswap`](./engines/hotswap-runtime/sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`v0.4.6+`) | In-place `ReqToTokenPool` & `GraphSharedOutput` HBM expansion, Zero-Copy CUDA IPC `WeightCache` + SpecDec fallback, all-rank ZMQ hot-swap hook | [EN](./engines/hotswap-runtime/sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/sglang-hotswap/README_zh.md) |
| [`vllm-hotswap`](./engines/hotswap-runtime/vllm-hotswap/) | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`v0.8.5+`) | Authenticated `/orsi/control` collective RPC, `RSIWorkerExtension` idempotent `@CustomOp` hot-rebind & `CUDAGraphWrapper` recapture | [EN](./engines/hotswap-runtime/vllm-hotswap/README.md) · [中文](./engines/hotswap-runtime/vllm-hotswap/README_zh.md) |
| [`vllm-ascend-hotswap`](./engines/hotswap-runtime/vllm-ascend-hotswap/) | [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend) (`v0.8.5rc1+`) | NPU `ACLGraphWrapper` global graph-pool regeneration (`torch_npu`), Triton-Ascend hot-rebind, persistent CANN `StaticKernel` cache | [EN](./engines/hotswap-runtime/vllm-ascend-hotswap/README.md) · [中文](./engines/hotswap-runtime/vllm-ascend-hotswap/README_zh.md) |
| [`ppu-sglang-hotswap`](./engines/hotswap-runtime/ppu-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PPU fork (CUDA-compat, `xpu_graph`) | Alibaba Pingtouge `PPU-ZW810E` via SGLang: in-place HBM expansion & graph recapture (`vendor=ppu`, `ppu-smi` detection), all-rank ZMQ hot-swap hook | [EN](./engines/hotswap-runtime/ppu-sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/ppu-sglang-hotswap/README_zh.md) |
| [`kunlun-sglang-hotswap`](./engines/hotswap-runtime/kunlun-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) + `sglang-kunlun` (`torch_xmlir`, `BKCL`) | Kunlunxin `P800` XPU via SGLang: boot `XMLIR` XPU decode graph preservation, chained OOT `sitecustomize` hooks, `xpu-smi` & `xcudart` environment hygiene | [EN](./engines/hotswap-runtime/kunlun-sglang-hotswap/README.md) · [中文](./engines/hotswap-runtime/kunlun-sglang-hotswap/README_zh.md) |

### 2. Per-Scenario Optimized Engine Releases ([`engines/releases/`](./engines/releases/))

Each scenario release documents the exact public base-engine commit, every file modified relative to public upstream, one-click `install_engine.sh` & `start_server.sh` scripts, and deterministic `verify_lossless.py` verification:

| Scenario Release Package | Public Base Engine & Starting Point | Cluster & Model | Verified Lossless Gain | Docs |
| :--- | :--- | :--- | :--- | :---: |
| [`vllm-ascend-16xAscend950DT-Qwen-VL`](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/) | `vLLM-Ascend` (`v0.32.0rc` / `v0.34.0rc1`) | 16× Ascend 950DT · `Qwen-VL` | **`0.50 → 9.60 QPS` (`19.2×` / `3.0×` vs. Expert)** & **`1.46×`** Batch | [EN](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md) · [中文](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md) |
| [`sglang-8xH800-Qwen-27B`](./engines/releases/sglang-8xH800-Qwen-27B/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-27B` | **`4.73×`** Online (`1069.6 → 5059.3 tok/s`) | [EN](./engines/releases/sglang-8xH800-Qwen-27B/README.md) · [中文](./engines/releases/sglang-8xH800-Qwen-27B/README_zh.md) |
| [`vllm-ascend-16xAscend910C-DS-V4.1`](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/) | `vLLM-Ascend` (`v0.8.5rc1`) | 16× Ascend 910C · `DS-V4.1` | **`2.69×`** Controlled (`3.01×` 24h) / **`4.46×`** Batch | [EN](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README.md) · [中文](./engines/releases/vllm-ascend-16xAscend910C-DS-V4.1/README_zh.md) |
| [`sglang-8xGPU-HM-DS-V4.1`](./engines/releases/sglang-8xGPU-HM-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× GPU-HM · `DS-V4.1` | **`4.10×`** Batch / **`2.43×`** Long-Horizon (`476`R) | [EN](./engines/releases/sglang-8xGPU-HM-DS-V4.1/README.md) · [中文](./engines/releases/sglang-8xGPU-HM-DS-V4.1/README_zh.md) |
| [`sglang-8xH800-Qwen-Next`](./engines/releases/sglang-8xH800-Qwen-Next/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-Next` | **`1.91×`** Online / **`1.79×`** Batch | [EN](./engines/releases/sglang-8xH800-Qwen-Next/README.md) · [中文](./engines/releases/sglang-8xH800-Qwen-Next/README_zh.md) |
| [`sglang-8xH20-DS-V4.1`](./engines/releases/sglang-8xH20-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H20 · `DS-V4.1` | **`1.27×`** Online / **`2.03×`** Batch (`282`R) | [EN](./engines/releases/sglang-8xH20-DS-V4.1/README.md) · [中文](./engines/releases/sglang-8xH20-DS-V4.1/README_zh.md) |
| [`sglang-4xH20-Hy4-Flash`](./engines/releases/sglang-4xH20-Hy4-Flash/) | `SGLang` (`baa9befa3815`) | 4× NVIDIA H20 · `Hy4-Flash` | **`1.32×`** Online / **`1.44×`** Batch | [EN](./engines/releases/sglang-4xH20-Hy4-Flash/README.md) · [中文](./engines/releases/sglang-4xH20-Hy4-Flash/README_zh.md) |
| [`vllm-8xH800-Qwen-27B`](./engines/releases/vllm-8xH800-Qwen-27B/) | `vLLM` (`v0.8.5`) | 8× NVIDIA H800 · `Qwen-27B` | **`1.31×`** Online (vs. `1.00×` baselines) | [EN](./engines/releases/vllm-8xH800-Qwen-27B/README.md) · [中文](./engines/releases/vllm-8xH800-Qwen-27B/README_zh.md) |

---

## Experimental Results (From Technical Report)

### 1. Main Controlled Online Serving Comparison (`Direct-Goal` vs. `Sequential` vs. `RedRSI-Serve`)

All three agentic methods are driven autonomously by the **identical frozen `DeepSeek` solver** starting from the exact same unmodified out-of-the-box base engine (`1.00×`) with zero cross-method information or runtime leakage:

| Cluster & Model | Base-Engine | Method | Base (tok/s) | Optimized (tok/s) | Speedup | Latency (s) | Trials | Dev. Busy |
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

*(Note: Extending the 5-hour controlled `16× Ascend 910C (DS-V4.1)` run to a 24-hour / 271-trial long-horizon continuation further raises lossless throughput to `256.3 tok/s`, or `3.01×`.)*

<p align="center">
  <img src="./assets/figures/fig_convergence_6scenarios.png" width="100%" alt="Controlled Convergence Trajectories Across Six Heterogeneous Online Serving Scenarios" />
</p>

### 2. High-Concurrency Batch Generalization & Multi-Tier Runtime Breakdown

| Cluster | Model | Base-Engine | Base (tok/s) | Optimized (tok/s) | Speedup | Dev. Busy | E2E Fidelity ($\overline{\Delta p}$) |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| **16× Ascend 910C** | `DS-V4.1` | `vLLM-Ascend` | 96.3 | **429.7** | **`4.46×`** | 45.0% | `0.0149` (Pass) |
| **8× GPU-HM** | `DS-V4.1` | `SGLang` | 1125.9 | **4605.9** | **`4.10×`** | 68.4% | **`0.0000`** |
| **8× NVIDIA H20** | `DS-V4.1` | `SGLang` | 504.3 | **1026.1** | **`2.03×`** | 61.2% | **`0.0000`** |
| **8× NVIDIA H800** | `Qwen-Next` | `SGLang` | 1245.0 | **2229.6** | **`1.79×`** | 49.0% | **`0.0000`** |
| **16× Ascend 950DT** | `Qwen-VL` | `vLLM-Ascend` | 1612.1 | **2353.4** | **`1.46×`** | 62.9% | **`0.0000`** |
| **4× NVIDIA H20** | `Hy4-Flash` | `SGLang` | 594.9 | **854.4** | **`1.44×`** | 37.2% | **`0.0000`** |

<p align="center">
  <img src="./assets/figures/fig_hotswap_breakdown.png" width="92%" alt="Verification Latency Hierarchy and Per-Trial Wall-Clock Time Breakdown" />
</p>

### 3. Long-Horizon From-Scratch Evolution on `16× Ascend 950DT` (`0.50 → 9.60 QPS`, `19.2×`)

Starting from initial `0.50 QPS` single-instance bring-up on `16× Ascend 950DT` (`Qwen-VL` multimodal agent traffic, ~40K average context, full native vision resolution, zero token pruning), RedRSI-Serve autonomously synthesizes and verifies **23 lossless milestones across five stages** to reach **`9.60 QPS` (`19.2×` total speedup, `3.0×` vs. the `3.20 QPS` Human Expert baseline)** while passing `100%` of `>2,000` online accuracy evaluations ([release package](./engines/releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md)):

<p align="center">
  <img src="./assets/figures/fig_950dt_long_horizon.png" width="100%" alt="16xAscend 950DT Qwen-VL Five-Stage Autonomous Lossless Evolution: 0.50 to 9.60 QPS (19.2x)" />
</p>

### 4. Outer-Loop Workflow Meta-Evolution (`Exp 1 → Exp 9`) & Scoped Memory

<p align="center">
  <img src="./assets/figures/fig_workflow_meta_evolution.png" width="96%" alt="Outer-Loop Workflow Meta-Evolution (Exp 1 to Exp 9) and Scoped Experience Memory Ablation" />
</p>

---

## Reproducing Paper Benchmarks & Deploying Scenario Engines

To reproduce the published throughput speedups or deploy any of the 8 pre-optimized scenario patches directly **without needing an LLM API key**, use [`engines/run_3way_ablation.py`](./engines/run_3way_ablation.py) and [`engines/verify_lossless.py`](./engines/verify_lossless.py).

`run_3way_ablation.py` automatically selects each scenario's paper-matched `(requests, concurrency, input_tokens, output_tokens)` workload profile and evaluates three controlled configurations under identical client load and deterministic `temperature=0.0` golden parity checks:
1. **`minimal` (`T0`)**: Out-of-the-box minimal runnable deployment + vanilla unpatched base engine;
2. **`vanilla-engine` (`T1`)**: Unified optimized deployment configuration + vanilla unpatched base engine;
3. **`full` (`T2`)**: Unified optimized deployment configuration + RedRSI-Serve patched engine (`engine.patch`).

```bash
# 1) List all 8 scenario bundles and their auto-selected workload & reproduction tier:
python3 engines/run_3way_ablation.py --list

# 2) Run controlled 3-way throughput & lossless parity evaluation on a matching cluster:
python3 engines/run_3way_ablation.py \
  --scenario sglang-8xH800-Qwen-27B \
  --model-path /path/to/your/Qwen-27B \
  --output-json runs/ablation_result.json

# 3) Or install & launch an optimized scenario server directly for serving:
cd engines/releases/sglang-8xH800-Qwen-27B
bash install_engine.sh
MODEL_PATH=/path/to/your/Qwen-27B bash start_server.sh
```

| Scenario Bundle | Auto-Selected Paper Workload (`Req / Conc / In / Out`) | Reproduction Mode | Paper Reference Speedup |
| :--- | :---: | :---: | :--- |
| `sglang-8xH800-Qwen-27B` | `48 / 48 / 3840 / 192` | Controlled Throughput | **`4.73×`** Online (`1069.6 → 5059.3 tok/s`) |
| `vllm-8xH800-Qwen-27B` | `48 / 48 / 3840 / 192` | Controlled Throughput | **`1.31×`** Online (`991.1 → 1294.7 tok/s`) |
| `sglang-8xH800-Qwen-Next` | `48 / 48 / 3840 / 192` | Controlled Throughput | **`1.91×`** Online / **`1.79×`** Batch |
| `sglang-4xH20-Hy4-Flash` | `48 / 48 / 3840 / 192` | Controlled Throughput | **`1.32×`** Online / **`1.44×`** Batch |
| `sglang-8xH20-DS-V4.1` | `48 / 48 / 3840 / 192` | Controlled Throughput | **`1.27×`** Online / **`2.03×`** Batch |
| `sglang-8xGPU-HM-DS-V4.1` | `128 / 128 / 3840 / 256` | Controlled Throughput | **`4.10×`** Batch (`1125.9 → 4605.9 tok/s`) |
| `vllm-ascend-16xAscend910C-DS-V4.1` | `48 / 32 / 3840 / 192` | Controlled Throughput | **`2.69×`** Online (`3.01×` 24h) / **`4.46×`** Batch |
| `vllm-ascend-16xAscend950DT-Qwen-VL` | `16 / 8 / 16384 / 256` | Long-Context Synthetic | **`0.50 → 9.60 QPS` (`19.2×`)** Online / **`1.46×`** Batch |

*(Note: For `16× Ascend 950DT`, the `0.50 → 9.60 QPS` (`19.2×`) long-horizon result in the Technical Report is evaluated on a 4-node `12P:4D` disaggregated multimodal cluster (`~40K` average context, full native vision resolution), while `run_3way_ablation.py` runs a single-pool synthetic long-context benchmark for standalone functional and throughput verification.)*

---

## Testing & 0-GPU UI Preview

```bash
# Run the 0-GPU unit test suite (zero external pip packages needed):
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Preview the bilingual Terminal TUI & Web Observatory on any laptop without a GPU:
./redrsi-serve demo --once
./redrsi-serve demo --web --web-port 8899
```

---

## Technical Report & Citation

- **arXiv Release (`2026-12-11`)**: [**arXiv:2612.18163**](https://arxiv.org/abs/2612.18163) · [**arXiv PDF**](https://arxiv.org/pdf/2612.18163)
- **Full Technical Report (Repo PDF)**: [**`docs/RedRSI-Serve_Technical_Report.pdf`**](./docs/RedRSI-Serve_Technical_Report.pdf)
- **Abstract & Section-to-Codebase Mapping**: [**`docs/technical_report/`**](./docs/technical_report/README.md)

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

## License & Third-Party Distribution Notice

This project is licensed under the [**Apache License 2.0**](./LICENSE) (see [`NOTICE`](./NOTICE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)).

### 1. Source Repository Scope
- **Core Control Plane (`redrsi_serve/*`)**: 100% original Python source relying exclusively on the Python ($\ge 3.9$) Standard Library (`dependencies = []` in `pyproject.toml`). **Zero** third-party binaries, container base layers, hardware vendor SDKs (`CUDA` / `CANN`), or pretrained model checkpoints are bundled in this repository.
- **Engine Patch Bundles (`engines/**/*.patch`)**: Unified text diffs against public Apache-2.0 upstream engines (`SGLang`, `vLLM`, `vLLM-Ascend`). All upstream `Copyright` / `SPDX` headers, modification markers, and attribution notices are retained pursuant to Section 4 of the Apache License 2.0 (see [`NOTICE`](./NOTICE)).

### 2. Downstream Container Image, SDK Bundle, or On-Premise Private Deployment Notice
Operating `RedRSI-Serve` internally or exposing an online inference API generally does not constitute software redistribution. However, if you **package and distribute a container image, offline SDK bundle, or customer on-premise deployment** containing external runtime components, third-party distribution obligations apply (detailed in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)):
1. **Permissive Open-Source Serving Stack (`SGLang`, `vLLM`, `vLLM-Ascend`, `FlashInfer`, `Mooncake`, `Transformers` — `Apache-2.0`; `Triton`, `TileLang`, `FastAPI` — `MIT`; `PyTorch`, `CUTLASS` — `BSD-3-Clause`)**: Include the corresponding license texts, upstream `COPYRIGHT` / `NOTICE` files, and modification notices in your distributed image or SDK documentation.
2. **Dynamic System & Messaging Libraries (`PyZMQ` / `libzmq` — `MPL-2.0` / `BSD` / `LGPL`; Linux Base OS Packages — `LGPL` / `GPL`)**: Keep `libzmq` dynamically linked (`.so`), disclose any file-level modifications to `MPL-2.0` files if modified, and provide an image SBOM / upstream OS source-package offer where required by Linux base-layer licenses.
3. **Hardware Vendor Proprietary SDKs (`NVIDIA CUDA / NCCL` & `Huawei Ascend CANN`)**:
   - *NVIDIA CUDA*: Redistribute only runtime libraries explicitly permitted under *Attachment A* of the NVIDIA CUDA Toolkit EULA (or build upon official `nvcr.io/nvidia/cuda` base containers under the NVIDIA Container License).
   - *Huawei Ascend CANN*: While `vllm-ascend` and `torch_npu` are open-source (`Apache-2.0` / `BSD-3-Clause`), the underlying Huawei `CANN` toolkit/kernels/drivers are proprietary vendor software. Do **not** bundle or redistribute proprietary `CANN` packages inside commercial customer images without vendor authorization; require the target host environment to mount or pre-install licensed `CANN`.
4. **Pretrained Model Weights**: Verify each model checkpoint's standalone license (e.g., *DeepSeek Model License* acceptable-use pass-through clauses or model-specific commercial terms) before bundling weights in customer deliveries.
