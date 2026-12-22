# RedRSI-Serve 开源引擎仓库：支持热更新的基础引擎运行时 & 全场景无损优化发布包

[English Overview](./README.md) · [技术报告](../docs/technical_report/README_zh.md)

为确保开源合规与一键可复现性，`engines/` 下所有引擎均严格采用 **“公开版上游引擎起点（`SGLang` / `vLLM` / `vLLM-Ascend`）+ 纯净无损补丁包（`*.patch`）+ 中英双语修改说明（`README.md` / `README_zh.md`）”** 形式发布，不包含任何私有数据或有损近似。

---

## 1. 支持三层热更新的 RSI 定制基础引擎（[`engines/hotswap-runtime/`](./hotswap-runtime/)）

基于公开推理引擎二次开发，提供 **Tier-1（`~1s` 策略热刷新）**、**Tier-2（`~10s` 算子与静态图原地热切换）** 与 **Tier-3（`~30s` 零磁盘 I/O 常驻权重/编译图缓存重启）**，并**默认预集成 AST 校验的 Day-0 无损加速基底**（`redrsi_serve/base_optimizations.py`），让用户开箱即获得高吞吐推理速度（如需做受控学术消融对比纯原生 `1.00×` 基线，可传 `--minimal-base` / `--minimal-baseline`）：

| 基础引擎包 | 公开版上游起点 | 热更新机制与预集成 Day-0 无损加速内容 | 文档 |
| :--- | :--- | :--- | :---: |
| [`sglang-hotswap`](./hotswap-runtime/sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`v0.4.6+`) | `ReqToTokenPool` / `GraphSharedOutput` 显存原地扩容、零拷贝 CUDA IPC `WeightCache`、积压感知 Prefill 准入（批爬升提速 `2×`）、贪心 `argmax` 零分配采样快速路径 | [EN](./hotswap-runtime/sglang-hotswap/README.md) · [中文](./hotswap-runtime/sglang-hotswap/README_zh.md) |
| [`vllm-hotswap`](./hotswap-runtime/vllm-hotswap/) | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`v0.8.5+`) | Token 鉴权 `/orsi/control` 分布式控制路由、`RSIWorkerExtension` 幂等 `@CustomOp` 重绑定与 `CUDAGraphWrapper` 重捕获、纯文本跳过多模态容器深拷贝及 `top_k` 直接阈值掩码 | [EN](./hotswap-runtime/vllm-hotswap/README.md) · [中文](./hotswap-runtime/vllm-hotswap/README_zh.md) |
| [`vllm-ascend-hotswap`](./hotswap-runtime/vllm-ascend-hotswap/) | [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend) (`v0.8.5rc1+`) | 昇腾 `ACLGraphWrapper` 全局图内存池安全重建（`torch_npu`）、Triton-Ascend 热替换、纯文本多模态深拷贝旁路（910C 单项 `+35.3%`）与预分配 MoE 路由缓冲 | [EN](./hotswap-runtime/vllm-ascend-hotswap/README.md) · [中文](./hotswap-runtime/vllm-ascend-hotswap/README_zh.md) |
| [`ppu-sglang-hotswap`](./hotswap-runtime/ppu-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PPU 分支（CUDA 兼容层、`xpu_graph`） | 平头哥 `PPU-ZW810E` 经 SGLang 接入：原地显存扩容与图重捕获（`vendor=ppu`、`ppu-smi` 识别）、积压感知 Prefill 准入与贪心 `argmax` 快速路径 | [EN](./hotswap-runtime/ppu-sglang-hotswap/README.md) · [中文](./hotswap-runtime/ppu-sglang-hotswap/README_zh.md) |
| [`kunlun-sglang-hotswap`](./hotswap-runtime/kunlun-sglang-hotswap/) | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) + `sglang-kunlun`（`torch_xmlir`、`BKCL`） | 昆仑芯 `P800` XPU 经 SGLang 接入：开箱解锁 `XMLIR` 静态解码图（`+84.1%`）、原生 C++ `kunlun_ops` GDN（`causal_conv1d_update` + 缓存权重递推解码）、零死掩码 BF16 XBLAS 稀疏注意力 QSA（`+65.6%`）、预缩放 `HyperConnection`（每步减少 `240+` 核函数）、96GB 全显存常驻 `PLE` 与智能 `TP×DP` 多副本拓扑 | [EN](./hotswap-runtime/kunlun-sglang-hotswap/README.md) · [中文](./hotswap-runtime/kunlun-sglang-hotswap/README_zh.md) |

---

## 2. 技术报告全场景无损优化引擎发布包（[`engines/releases/`](./releases/)）

每个场景独立打包发布，硬件与模型命名均与技术报告严格一致，明确标注公开版引擎起点、逐文件修改清单、一键安装启动脚本及端到端无损精度校验命令：

| 场景优化引擎包 | 公开版基础引擎与起点 Commit | 硬件集群与模型 | 实测无损加速效果 | 文档 |
| :--- | :--- | :--- | :--- | :---: |
| [`vllm-ascend-16xAscend950DT-Qwen-VL`](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/) | `vLLM-Ascend` (`v0.32.0rc` / `v0.34.0rc1`) | 16× Ascend 950DT · `Qwen-VL` | 在线 **`0.50 -> 9.60 QPS`（`19.2×` / 专家 `3.0×`）** & Batch **`1.46×`** | [EN](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/README.md) · [中文](./releases/vllm-ascend-16xAscend950DT-Qwen-VL/README_zh.md) |
| [`sglang-8xH800-Qwen-27B`](./releases/sglang-8xH800-Qwen-27B/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-27B` | 在线 **`4.73×`**（`1069.6 -> 5059.3 tok/s`） | [EN](./releases/sglang-8xH800-Qwen-27B/README.md) · [中文](./releases/sglang-8xH800-Qwen-27B/README_zh.md) |
| [`vllm-ascend-16xAscend910C-DS-V4.1`](./releases/vllm-ascend-16xAscend910C-DS-V4.1/) | `vLLM-Ascend` (`v0.8.5rc1`) | 16× Ascend 910C · `DS-V4.1` | 受控在线 **`2.69×`**（24h 长程 `3.01×`）/ 高并发 Batch **`4.46×`** | [EN](./releases/vllm-ascend-16xAscend910C-DS-V4.1/README.md) · [中文](./releases/vllm-ascend-16xAscend910C-DS-V4.1/README_zh.md) |
| [`sglang-8xGPU-HM-DS-V4.1`](./releases/sglang-8xGPU-HM-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× GPU-HM · `DS-V4.1` | 高并发 Batch **`4.10×`** / 长程演化 **`2.43×`** (`476`轮) | [EN](./releases/sglang-8xGPU-HM-DS-V4.1/README.md) · [中文](./releases/sglang-8xGPU-HM-DS-V4.1/README_zh.md) |
| [`sglang-8xH800-Qwen-Next`](./releases/sglang-8xH800-Qwen-Next/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H800 · `Qwen-Next` | 在线 **`1.91×`** / 高并发 Batch **`1.79×`** | [EN](./releases/sglang-8xH800-Qwen-Next/README.md) · [中文](./releases/sglang-8xH800-Qwen-Next/README_zh.md) |
| [`sglang-8xH20-DS-V4.1`](./releases/sglang-8xH20-DS-V4.1/) | `SGLang` (`baa9befa3815`) | 8× NVIDIA H20 · `DS-V4.1` | 在线 **`1.27×`** / 高并发 Batch **`2.03×`** (`282`轮) | [EN](./releases/sglang-8xH20-DS-V4.1/README.md) · [中文](./releases/sglang-8xH20-DS-V4.1/README_zh.md) |
| [`sglang-4xH20-Hy4-Flash`](./releases/sglang-4xH20-Hy4-Flash/) | `SGLang` (`baa9befa3815`) | 4× NVIDIA H20 · `Hy4-Flash` | 在线 **`1.32×`** / 高并发 Batch **`1.44×`** | [EN](./releases/sglang-4xH20-Hy4-Flash/README.md) · [中文](./releases/sglang-4xH20-Hy4-Flash/README_zh.md) |
| [`vllm-8xH800-Qwen-27B`](./releases/vllm-8xH800-Qwen-27B/) | `vLLM` (`v0.8.5`) | 8× NVIDIA H800 · `Qwen-27B` | 在线 **`1.31×`**（基线方法均停滞于 `1.00×`） | [EN](./releases/vllm-8xH800-Qwen-27B/README.md) · [中文](./releases/vllm-8xH800-Qwen-27B/README_zh.md) |
