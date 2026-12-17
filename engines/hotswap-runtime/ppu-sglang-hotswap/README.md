# RSI-Adapted SGLang Hot-Swap Base Engine for PPU (`ppu-sglang-hotswap`)

[中文说明](./README_zh.md)

This package provides the RSI-adapted hot-swap serving engine for **Alibaba Pingtouge Zhenwu PPU (`PPU-ZW810E`)**, as a first-class backend on par with `vllm-ascend-hotswap`. It enables the full multi-tier hot-swap pipeline (`Tier-1` live policy refresh, `Tier-2` in-place code & graph recapture, `Tier-3` zero-disk-IPC weight cache) out of the box.

## 1. Why SGLang, not vLLM

On PPU nodes the accelerator is exposed to PyTorch through a **CUDA-compatible fork** (`inference-xpu-pytorch-opt`): `torch.cuda` reports 16× `PPU-ZW810E`, while `torch.xpu` exists but has zero devices and vLLM/`torch_npu` are absent. The production runtime is therefore **SGLang**, and PPU is modeled as an SGLang-family backend (`--engine-kind sglang`) with a distinct accelerator vendor (`vendor=ppu`). This is detected by `ppu-smi -L` and `PPU_*` environment variables (see `skills/ppu-810e/SKILL.md`).

## 2. Public Base-Engine Starting Point

- **Public Upstream Repository**: [`sgl-project/sglang`](https://github.com/sgl-project/sglang.git)
- **PPU Serving Image**: `sglang:v0.5.x-ppu2.x` (PPU fork carrying the `xpu_graph` / XPUGraph backend)
- **License**: Apache-2.0 (public upstream code + RedRSI-Serve open-source hot-swap patch & hooks)

## 3. Modifications Relative to Public SGLang

See [`hotswap_ppu.patch`](./hotswap_ppu.patch) for the exact reference diff. The hot-swap hooks are backend-agnostic Python and work unchanged on PPU because the device presents as `torch.cuda`:

| Component | Modification |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | Adds `ReqToTokenPool.orsi_expand_in_place()` for in-place HBM resize of `req_to_token` / `req_generation` (`<5ms`, 0s weight reload), preserving tensor identity across attention backends. |
| `python/sglang/srt/model_executor/graph_shared_output.py` | Adds `GraphSharedOutput.orsi_expand_in_place()` so `cuda_graph_max_bs_decode` hot-swaps expand shared logits buffers in place. On PPU the captured graph is XPUGraph, exposed through the same CUDA-compat graph API. |
| `python/sglang/srt/arg_groups/model_path_hook.py` & `weight_cache/ipc_loader.py` | Zero-copy CUDA IPC weight cache (`--weight-cache-mode client`) coexisting with speculative decoding; PPU's `weight_cache/ipc_loader` and `ReqToTokenPool` are present in the PPU SGLang fork. |
| `hook_site/sitecustomize.py` -> `redrsi_serve/sglang_hot_hook.py` | All-rank ZMQ control hook extending `/set_internal_state` with Tier-1 live scheduler refresh, Tier-2 symbol rebinding + graph recapture, and atomic rollback. |

## 4. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: CLI one-click preparation (PPU pods are usually offline -> offline snapshot of the installed sglang)
./redrsi-serve prepare-engine --backend ppu --target ./workspace/ppu-sglang-hotswap

# Start autonomous optimization (engine-kind stays sglang; PPU vendor is auto-detected via ppu-smi)
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/ppu-sglang-hotswap --engine-kind sglang

# Option B: direct installer (offline pods auto-snapshot the installed sglang package)
bash engines/hotswap-runtime/ppu-sglang-hotswap/install_hotswap_engine.sh ./workspace/ppu-sglang-hotswap
```

## 5. PPU-Specific Notes

- Detection: `ppu-smi -L` (16× `PPU-ZW810E`), `PPU_SDK` / `PPU_HOME` / `PPU_VERSION`, `torch.cuda.get_device_name(0)`.
- Do **not** add `torch.xpu` to the operator probe: on PPU it has zero devices; graph replay uses `torch.cuda.CUDAGraph` through the compat layer.
- Communication is PCCL / `PPU_*`, not NCCL/HCCL — the Ascend comm skills do not apply.
- Precision golden/tolerance should be recalibrated on 810E before accepting hot-swap candidates.
