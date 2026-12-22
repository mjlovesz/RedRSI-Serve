---
name: kunlun-p800
description: Baidu Kunlunxin XPU (P800 / P800 OAM 96GB) inference optimization playbook for SGLang + sglang-kunlun (`torch_xmlir`, `xcudart`, `BKCL`, and boot-captured XPU decode graphs).
---

# Kunlunxin P800 (昆仑芯 P800) Inference Playbook — SGLang (`sglang-kunlun`)

## 1. Hardware & Runtime Fundamentals
- Device: **Kunlunxin `P800` / `P800 OAM`** (96 GiB HBM per XPU, `arch="kl3_xpu"`, high-bandwidth BKCL interconnect).
- **Runtime Stack**: `SGLang` + out-of-tree plugin `sglang_kunlun` running atop `torch_xmlir`, `xcudart` CUDA-compatibility shim, and **`BKCL`** collectives (`--engine-kind sglang`, `vendor=kunlun`, `--attention-backend kunlun`).
- **Device Inventory (`xpu-smi`)**: Always invoke `xpu-smi` with `LD_LIBRARY_PATH=""` so container `/usr/local/cuda` libraries do not conflict with Kunlun host driver shims. Never rely on `nvidia-smi`.

## 2. Environment & Library Hygiene (Enforced by RedRSI-Serve)
- `native_environment()` and `EngineLifecycleMixin.build_env()` automatically:
  - Restore `XPU_*`, `CXPU_*`, `XMLIR_*`, `BKCL_*`, `XCCL_*` variables from PID 1 across SSH sessions;
  - Mirror `XPU_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`;
  - Strip conflicting `/usr/local/nvidia` and `/usr/local/cuda` paths from `LD_LIBRARY_PATH` while prepending `xcudart/lib` and `torch_xmlir/lib`;
  - Enable `XMLIR_FORCE_USE_XPU_GRAPH=1`, `XMLIR_ENABLE_FAST_FC=1`, `XPU_USE_FAST_SWIGLU=1`, `XPU_USE_DEFAULT_CTX=1`, `XMLIR_CUDNN_ENABLED=1`, `CUDA_GRAPH_OPTIMIZE_STREAM=1`, and `SGLANG_IS_FLASHINFER_AVAILABLE=False`.
- `_install_hot_hook_shim()` chain-loads downstream `sitecustomize.py` so `sglang_kunlun` OOT hooks remain active when RedRSI-Serve's hot-swap finder is installed.

## 3. Pre-Integrated Day-0 Kunlun XPU Base Optimizations (`redrsi_serve/base_optimizations.py`)
- When preparing `kunlun-sglang-hotswap` or starting `RedRSI-Serve` without `--minimal-baseline`, `apply_base_engine_optimizations(..., vendor="kunlun")` automatically pre-integrates:
  - **XPU Static Decode Graph Unlock (`+84.1%`)**: Sets `KunlunSRTPlatform.capabilities = PlatformCapabilities(graph_capture=True)` so `XMLIR_FORCE_USE_XPU_GRAPH=1` captures compact power-of-2 decode graphs `(1, 4, 8, 16, 32, 64)` out of the box.
  - **Native C++ `kunlun_ops` GDN & Norm/MoE Fast-Paths**: Dispatches `GDN` 1-token conv updates to C++ `kunlun_ops.causal_conv1d_update` (`0` D2H syncs) and `packed_decode` to `kunlun_ops.fused_recurrent_gated_delta_rule_packed_decode` with cached `(A_log.float(), dt_bias)` weights (`-60` kernels/tok), hoists 4D `kunlun_ops.reshape_and_cache`, and pre-scales `(1/hc)` weights + fuses `torch.addcmul` in `HyperConnection` (`-240+` kernels/tok).
  - **Dead-Mask-Free BF16 XBLAS QSA (`+65.6%`) & HBM-Resident PLE**: Removes `1.3 GB/tok` redundant FP32 `zeros_like` masks in `_forward_paged_attention`, runs QSA Indexer & paged decode on BF16 XBLAS `torch.bmm`/`torch.matmul`, caches out-of-graph QSA replay ring offsets, and keeps `PLE` tables HBM-resident on 96GB P800 OAM under `TP_min × DP_max` (`TP=2 × DP=4` on 8×96GB P800, with `--disable-radix-cache` when `DP>1` on hybrid linear-attention models to avoid `extra_buffer` multi-DP deadlocks).
- **In-Place Graph Preservation During Hot-Swap**: Destroying and recapturing `torch_xmlir` / `BKCL` `CUDAGraph` objects inside a live worker process can corrupt XPU graph memory. Therefore, `sglang_hot_hook._recapture_decode_graph_cleanly()` **preserves the boot-captured Kunlun decode graph in-place** (`kunlun_decode_graph_preserved`) during `Tier-2` `hot_code` swaps:
  - Out-of-graph decode metadata builders (`init_forward_metadata_replay_cuda_graph`, `init_forward_metadata_out_graph`), prefill paths, RadixCache, and scheduler policies hot-swap immediately in `Tier-1` / `Tier-2` (`1–10s`);
  - In-graph XPU kernel / topology modifications must be evaluated via `Tier-3` cached reload (`--allow-cold-restart`).

## 4. Optimization Priorities & Pitfalls
- **DO**:
  - Prioritize `(TP, DP, EP)` topology alignment with BKCL bandwidth, compact `cuda_graph_bs` buckets, chunked prefill sizing, and eliminating host `.item()` / device-to-host syncs in `sglang_kunlun` attention/MoE metadata preparation;
  - Use `--sampling-backend pytorch` and `--attention-backend kunlun`.
- **DON'T**:
  - Do NOT enable NVIDIA-only flags (`flashinfer`, `cutlass`, `enable_nccl_nvls`, `enable_symm_mem`, `trtllm`);
  - Do NOT force in-process XPU `CUDAGraph` teardown + recapture without a clean worker restart.
