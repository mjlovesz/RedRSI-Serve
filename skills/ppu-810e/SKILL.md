---
name: ppu-810e
description: Alibaba Pingtouge Zhenwu PPU (PPU-ZW810E) inference optimization playbook for SGLang on the CUDA-compat PyTorch fork; device detection, hot-swap hooks, XPUGraph, PCCL and precision calibration.
---

# PPU-ZW810E (真武 810E) Inference Playbook — SGLang on CUDA-compat

## 1. Hardware & Runtime Fundamentals (verified on-node)
- Device name from `torch.cuda.get_device_name(0)` is **`PPU-ZW810E`** (Alibaba Pingtouge / Zhenwu 810E); a node carries **16** devices, each **96 GiB HBM**.
- **CRITICAL DEVICE RULE**: PPU is exposed through a **CUDA-compatible PyTorch fork** (`inference-xpu-pytorch-opt`, e.g. torch 2.13 built for PPU). `torch.cuda.is_available() == True` and `torch.cuda.device_count() == 16`. `torch.xpu` namespace may exist but reports **zero devices** — never target `torch.xpu` or Intel-XPU kernels.
- There is **no `nvidia-smi`** device inventory in the serving sense; use **`ppu-smi -L`** (prints `PPU 0: PPU-ZW810E ...` ×16). Host modules are `alixpu` / `alixpu_peermem` / `alipci`, env includes `PPU_SDK=/opt/pg1`, `PPU_HOME=/usr/local/PPU_SDK`, `PPU_VERSION=2.2.1`.
- The serving engine is **SGLang** (`sglang` + `flashinfer` + `triton` present); `vllm`, `vllm_ascend`, `vllm_xpu`, `torch_xpu` are **absent**. Model this as `--engine-kind sglang` with accelerator `vendor=ppu` (NOT a new engine-kind, NOT the vLLM worker-extension path).

## 2. Detection & Env Signals (what RedRSI keys on)
- `detect_accelerator_profile()` detects PPU when `ppu-smi` is on PATH or any of `PPU_SDK` / `PPU_HOME` / `PPU_VERSION` / `PPU_VISIBLE_DEVICES` is set → returns `vendor=ppu`, `visible_env=CUDA_VISIBLE_DEVICES`, `native_ext_backend=nvcc_cuda`, `mem_gb≈96`.
- `doctor` recommends `engine_kind=sglang` for `vendor=ppu`.
- `native_environment()` restores inherited `PPU_*` / `ALIXPU_*` / `PCCL_*` env prefixes and PPU SDK library dirs that are lost across SSH/login. Keep `LD_LIBRARY_PATH` including `${PPU_HOME}/lib` and `${PPU_SDK}/lib`.
- `references/hardware_backend_matrix.json → ppu_profiles.ppu_zw810e` records the canonical profile.

## 3. Hot-Swap Hooks Present on PPU SGLang (verified)
The PPU SGLang fork already carries the hooks RedRSI needs, so `ppu-sglang-hotswap` only adds the thin AST-verified `orsi_*` helpers (see `engines/hotswap-runtime/ppu-sglang-hotswap/`):
- `set_internal_state` in `internal_state.py`, `http_server.py`, `tokenizer_control_mixin.py`, `io_struct.py`, `dspark_sps_profiler.py` → Tier-1 live scheduler refresh + all-rank ZMQ control.
- `WeightCache` / `ipc_loader` (`weight_cache/daemon.py`, `weight_cache/transport.py`, `model_loader/loader.py`) → Tier-3 zero-disk IPC weight cache.
- `ReqToTokenPool`, `graph_pool_handle`, and XPUGraph backends (`xpu_full_graph_backend.py`, `xpu_graph_runner.py`, `xpu_piecewise_backend.py`) → Tier-2 in-place resize + graph recapture. PPU captures graphs via XPUGraph but exposes them through the same CUDA-compat graph API, so `torch.cuda.CUDAGraph` path in `sglang_hot_hook.py` applies.
- `--device` accepts `cuda/xpu/hpu/npu/cpu`; `--sampling-backend` includes `intel_xpu`/`ascend`; `mm-attention-backend` includes `xpu_attn`.

## 4. Operator Probe & Native Extensions
- `operator_probe` accepts `device.type in ("cuda","npu")`; PPU arrives as `cuda` and uses `torch.cuda.CUDAGraph` for the two-seed graph-replay equivalence check. **Do not add `xpu`** (zero devices).
- Native CUDA extensions compile with the CUDA-compat nvcc toolchain (`native_ext_backend=nvcc_cuda`); `.cu` sources and `--use_fast_math` are valid. CUTLASS / FlashInfer / DeepGEMM kernels are usable on PPU.

## 5. Communication & Multi-Node
- Interconnect is **PCCL / `PPU_*`**, not NCCL (CUDA) or HCCL (Ascend). The Ascend `parallel-topology-and-comm` and NCCL/NVLS/DeepEP guardrails do **not** apply; do not enable `enable_nccl_nvls` / `enable_symm_mem` expecting NCCL semantics.
- For multi-node, prefer SGLang's TP/EP over PCCL; verify PCCL process-group init and IB device selection on the actual cluster before enabling.

## 6. Precision & SOL Calibration (required before accepting candidates)
- Recalibrate golden outputs / lossless tolerance on 810E (like every new backend) before trusting the Δp acceptance gate; INT8/W8A8 and block-wise FP8 quantization config must be recognized by `_infer_bytes_per_weight`.
- `governance/roofline.py` has conservative placeholder specs for `PPU-ZW810E`; override with measured `probed_hw` / `accelerator_profile` once on-device profiling (TFLOPS, HBM BW) is available.

## 7. Do / Don't
- DO use `--engine-kind sglang --backend ppu` (prepare-engine) and let `ppu-smi` auto-detect the vendor.
- DO preserve `PPU_*` env and SDK library paths; DO use `ppu-smi` for device inventory.
- DON'T switch to vLLM / `torch_npu` / `torch.xpu` paths; DON'T apply Ascend HCCL/NPUGraph or NVIDIA-only CUDA-IPC assumptions blindly.
- DON'T add `xpu` to the operator-probe device allowlist.
