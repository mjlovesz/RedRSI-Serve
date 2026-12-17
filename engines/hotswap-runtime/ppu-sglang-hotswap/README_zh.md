# 面向平头哥真武 PPU 的支持三层热更新 SGLang 基础引擎 (`ppu-sglang-hotswap`)

[English README](./README.md)

本目录是 RedRSI-Serve 针对 **平头哥真武 PPU（`PPU-ZW810E`）** 的 RSI 热更新基础引擎，作为与 `vllm-ascend-hotswap` 对等的一等后端，开箱支持 `Tier-1`（秒级策略热刷新）、`Tier-2`（10 秒级代码与图原地重捕获）、`Tier-3`（30 秒级零磁盘 IPC 权重缓存）全流程。

## 1. 为什么是 SGLang 而不是 vLLM

PPU 节点通过 **CUDA 兼容版 PyTorch 分支**（`inference-xpu-pytorch-opt`）向 PyTorch 暴露设备：`torch.cuda` 识别到 16 张 `PPU-ZW810E`，而 `torch.xpu` 存在但无设备、且没有 vLLM/`torch_npu`。因此生产运行时是 **SGLang**，PPU 被建模为 SGLang 家族后端（`--engine-kind sglang`），同时用独立的加速器厂商标识 `vendor=ppu`。识别依据是 `ppu-smi -L` 与 `PPU_*` 环境变量（见 `skills/ppu-810e/SKILL.md`）。

## 2. 公开版基础引擎起点

- **公开上游仓库**：[`sgl-project/sglang`](https://github.com/sgl-project/sglang.git)
- **PPU 服务镜像**：`sglang:v0.5.x-ppu2.x`（含 `xpu_graph` / XPUGraph 后端的 PPU 分支）
- **开源协议**：Apache-2.0（公开上游代码 + RedRSI-Serve 热更新补丁与运行时 Hook）

## 3. 相对公开版 SGLang 的修改内容

完整参考补丁见 [`hotswap_ppu.patch`](./hotswap_ppu.patch)。热更新 Hook 是平台无关的纯 Python，在 PPU 上无需改动即可工作，因为设备以 `torch.cuda` 形式呈现：

| 组件 | 修改内容 |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | 新增 `ReqToTokenPool.orsi_expand_in_place()`，显存中原地扩容（`<5ms`，0 秒权重重载），保持张量引用不变。 |
| `python/sglang/srt/model_executor/graph_shared_output.py` | 新增 `GraphSharedOutput.orsi_expand_in_place()`，热调整 `cuda_graph_max_bs_decode` 时原地扩展共享 logits 缓冲；PPU 上捕获的是 XPUGraph，复用同一 CUDA 兼容图 API。 |
| `python/sglang/srt/arg_groups/model_path_hook.py` & `weight_cache/ipc_loader.py` | 零拷贝 CUDA IPC 权重缓存与投机解码共存；PPU SGLang 分支已包含 `weight_cache/ipc_loader` 与 `ReqToTokenPool`。 |
| `hook_site/sitecustomize.py` -> `redrsi_serve/sglang_hot_hook.py` | 全 Rank ZMQ 控制钩子，扩展 `/set_internal_state` 支持 Tier-1 策略热刷新、Tier-2 符号重绑定与图重捕获、原子回滚。 |

## 4. 一键准备与启动 RedRSI-Serve 全流程

```bash
# 方式一：CLI 一键准备（PPU 节点通常离线，自动快照已安装的 sglang）
./redrsi-serve prepare-engine --backend ppu --target ./workspace/ppu-sglang-hotswap

# 一键启动自进化优化（engine-kind 仍为 sglang，PPU vendor 由 ppu-smi 自动识别）
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/ppu-sglang-hotswap --engine-kind sglang

# 方式二：直接执行安装脚本（离线节点自动快照已安装的 sglang）
bash engines/hotswap-runtime/ppu-sglang-hotswap/install_hotswap_engine.sh ./workspace/ppu-sglang-hotswap
```

## 5. PPU 专项说明

- 识别依据：`ppu-smi -L`（16× `PPU-ZW810E`）、`PPU_SDK`/`PPU_HOME`/`PPU_VERSION`、`torch.cuda.get_device_name(0)`。
- 不要向算子探针加入 `torch.xpu`：PPU 上它无设备，图重放走 `torch.cuda.CUDAGraph`（兼容层）。
- 通信是 PCCL / `PPU_*`，不是 NCCL/HCCL，昇腾通信 skills 不适用。
- 接受热更新前应在 810E 上重新校准精度 golden/容差。
