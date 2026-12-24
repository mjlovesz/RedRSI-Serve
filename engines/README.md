# RedRSI-Serve Open-Source Engines: Hot-Swap Base Runtimes & Per-Scenario Optimized Releases

[中文总览](./README_zh.md) · [Technical Report](../docs/technical_report/README.md)

To adhere strictly to open-source compliance and clean reproducibility, every engine package under `engines/` is distributed as **official public upstream base-engine references (`SGLang`, `vLLM`, `vLLM-Ascend`) + clean, auditable unified git patches (`*.patch`)** and bilingual (`README.md` / `README_zh.md`) documentation.

---

## 1. RSI-Adapted Hot-Swap Base Engines ([`engines/hotswap-runtime/`](./hotswap-runtime/))

Secondary developments atop public serving engines enabling **Tier-1 (`~1s`)** live policy refresh, **Tier-2 (`~10s`)** in-place kernel/graph hot-swapping, and **Tier-3 (`~30s`)** zero-disk-I/O cached restarts—now **pre-integrated with AST-verified Day-0 lossless base optimizations** (`redrsi_serve/base_optimizations.py`) so out-of-the-box deployments run at high throughput immediately (pass `--minimal-base` / `--minimal-baseline` for un-tuned `1.00×` academic baselines):

| Package | Public Upstream Starting Point | Key RSI Hot-Swap & Pre-Integrated Day-0 Base Optimizations | Docs |
| :--- | :--- | :--- | :---: |
| [`sglang-hotswap`](./hotswap-runtime/sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`v0.4.6+`) | In-place `ReqToTokenPool` & `GraphSharedOutput` HBM expansion, Zero-Copy CUDA IPC `WeightCache` + SpecDec draft fallback, backlog-aware prefill admission (`2×` faster batch ramp), greedy `argmax` sampler fast-path | [EN](./hotswap-runtime/sglang-hotswap/README.md) · [中文](./hotswap-runtime/sglang-hotswap/README_zh.md) |
| [`vllm-hotswap`](./hotswap-runtime/vllm-hotswap/) | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`v0.8.5+`) | Token-authenticated `/orsi/control` collective RPC, `RSIWorkerExtension` idempotent `@CustomOp` hot-rebind & `CUDAGraphWrapper` recapture, text-only multimodal deep-copy bypass & direct `top_k` threshold masking | [EN](./hotswap-runtime/vllm-hotswap/README.md) · [中文](./hotswap-runtime/vllm-hotswap/README_zh.md) |
| [`vllm-ascend-hotswap`](./hotswap-runtime/vllm-ascend-hotswap/) | [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend) (`v0.8.5rc1+`) | NPU `ACLGraphWrapper` global graph-pool regeneration (`torch_npu`), Triton-Ascend hot-rebind, text-only multimodal deep-copy bypass (`+35.3%` on 910C) & pre-allocated MoE routing buffers | [EN](./hotswap-runtime/vllm-ascend-hotswap/README.md) · [中文](./hotswap-runtime/vllm-ascend-hotswap/README_zh.md) |
| [`ppu-sglang-hotswap`](./hotswap-runtime/ppu-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PPU fork (CUDA-compat, `xpu_graph`) | Alibaba Pingtouge `PPU-ZW810E` via SGLang: in-place HBM expansion & graph recapture (`vendor=ppu`, `ppu-smi` detection), backlog-aware prefill admission & greedy `argmax` fast-path | [EN](./hotswap-runtime/ppu-sglang-hotswap/README.md) · [中文](./hotswap-runtime/ppu-sglang-hotswap/README_zh.md) |
| [`kunlun-sglang-hotswap`](./hotswap-runtime/kunlun-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) + `sglang-kunlun` (`torch_xmlir`, `BKCL`) | Kunlunxin `P800` XPU via SGLang: unlocked `XMLIR` XPU Static Decode Graph (`+84.1%`), C++ `kunlun_ops` GDN (`causal_conv1d_update` + cached-weight recurrent decode), dead-mask-free BF16 XBLAS QSA (`+65.6%`), pre-scaled `HyperConnection` (`-240+` kernels/tok), HBM-resident 96GB `PLE`, smart `TP×DP` multi-replica defaults | [EN](./hotswap-runtime/kunlun-sglang-hotswap/README.md) · [中文](./hotswap-runtime/kunlun-sglang-hotswap/README_zh.md) |

---

## 2. Per-Scenario RSI-Optimized Engine Releases ([`engines/releases/`](./releases/))

Ready-to-deploy lossless optimization bundles autonomously discovered and verified by `RedRSI-Serve` across the heterogeneous evaluation clusters in the Technical Report:

| Scenario Release | Public Base Engine & Starting Commit | Cluster & Model | Verified Lossless Speedup | Docs |
| :--- | :--- | :--- | :--- | :---: |
| [`vllm-ascend-16xAscend950DT-Qwen-VL`](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/) | `vLLM-Ascend` (`v0.32.0rc` / `v0.34.0rc1`) | 16× Ascend 950DT · `Qwen-VL` | **`0.50 -> 9.60 QPS` (`19.2×` / `3.0×` vs. Expert)** Online & **`1.46×`** Batch | [EN](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md) · [中文](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md) |
| [`sglang-8xH800-Qwen-27B`](./releases/sglang-8xH800-Qwen-27B/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-27B` | **`4.73×`** Online (`1069.6 -> 5059.3 tok/s`) | [EN](./releases/sglang-8xH800-Qwen-27B/README.md) · [中文](./releases/sglang-8xH800-Qwen-27B/README_zh.md) |
| [`vllm-ascend-16xAscend910C-DS-V4.1`](./releases/vllm-ascend-16xAscend910C-DS-V4.1/) | `vLLM-Ascend` (`v0.8.5rc1`) | 16× Ascend 910C · `DS-V4.1` | **`2.69×`** Controlled (`3.01×` 24h) / **`4.46×`** Batch | [EN](./releases/vllm-ascend-16xAscend910C-DS-V4.1/README.md) · [中文](./releases/vllm-ascend-16xAscend910C-DS-V4.1/README_zh.md) |
| [`sglang-8xGPU-HM-DS-V4.1`](./releases/sglang-8xGPU-HM-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× GPU-HM · `DS-V4.1` | **`4.10×`** Batch / **`2.43×`** Long-Horizon (`476`R) | [EN](./releases/sglang-8xGPU-HM-DS-V4.1/README.md) · [中文](./releases/sglang-8xGPU-HM-DS-V4.1/README_zh.md) |
| [`sglang-8xH800-Qwen-Next`](./releases/sglang-8xH800-Qwen-Next/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-Next` | **`1.91×`** Online / **`1.79×`** Batch | [EN](./releases/sglang-8xH800-Qwen-Next/README.md) · [中文](./releases/sglang-8xH800-Qwen-Next/README_zh.md) |
| [`sglang-8xH20-DS-V4.1`](./releases/sglang-8xH20-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H20 · `DS-V4.1` | **`1.27×`** Online / **`2.03×`** Batch (`282`R) | [EN](./releases/sglang-8xH20-DS-V4.1/README.md) · [中文](./releases/sglang-8xH20-DS-V4.1/README_zh.md) |
| [`sglang-4xH20-Hy4-Flash`](./releases/sglang-4xH20-Hy4-Flash/) | `SGLang` (`baa9befa3815`) | 4× NVIDIA H20 · `Hy4-Flash` | **`1.32×`** Online / **`1.44×`** Batch | [EN](./releases/sglang-4xH20-Hy4-Flash/README.md) · [中文](./releases/sglang-4xH20-Hy4-Flash/README_zh.md) |
| [`vllm-8xH800-Qwen-27B`](./releases/vllm-8xH800-Qwen-27B/) | `vLLM` (`v0.8.5`) | 8× NVIDIA H800 · `Qwen-27B` | **`1.31×`** Online (vs. `1.00×` baselines) | [EN](./releases/vllm-8xH800-Qwen-27B/README.md) · [中文](./releases/vllm-8xH800-Qwen-27B/README_zh.md) |
