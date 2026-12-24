# RSI-Adapted & Pre-Accelerated SGLang Hot-Swap Base Engine for Kunlunxin XPU (`kunlun-sglang-hotswap`)

[中文说明](./README_zh.md)

This package provides the RSI-adapted & Day-0 pre-accelerated hot-swap serving engine for **Baidu Kunlunxin XPU (`P800` / `P800 OAM`, 96 GiB)** running **SGLang + `sglang-kunlun`** (`torch_xmlir` + `xcudart` shim + `BKCL` collectives). It enables RedRSI-Serve's full multi-tier hot-swap pipeline (`Tier-1` live policy refresh, `Tier-2` out-of-graph symbol hot-rebinding with boot XPU decode graph preservation, and `Tier-3` cached worktree reload) while pre-integrating verified lossless Kunlun C++ operator & XPU Static Graph optimizations so out-of-the-box deployments run dramatically faster from the first request.

## 1. Runtime Architecture on Kunlunxin P800

On Kunlunxin `P800` pods, devices are managed by `xpu-smi` (`/dev/xpuctrl`, `XPU_VISIBLE_DEVICES`) and exposed to SGLang through `torch_xmlir`, `xcudart`, and the `sglang_kunlun` out-of-tree plugin (`attention_backend="kunlun"`). RedRSI-Serve detects `vendor=kunlun` automatically, cleans conflicting container NVIDIA `/usr/local/cuda` library paths so `xcudart` binds cleanly, enables `XMLIR_FORCE_USE_XPU_GRAPH=1` + `XMLIR_ENABLE_FAST_FC=1`, selects hardware-aligned `TP_min × DP_max` multi-replica topologies (e.g., `TP=2 × DP=4` for 35B MoE+PLE models and `TP=1 × DP=8` for 4B–7B models on `8× 96GB P800`), and chain-loads `sglang_kunlun`'s `sitecustomize.py` alongside `install_sglang_hot_hook()`.

## 2. Public Base-Engine Starting Point

- **Public Upstream Repositories**: [`sgl-project/sglang`](https://github.com/sgl-project/sglang.git) + `sglang-kunlun` plugin (`sglang_kunlun`)
- **License**: Apache-2.0 (public upstream code + RedRSI-Serve open-source hot-swap & lossless optimization patches)

## 3. Pre-Integrated Hot-Swap & Day-0 Lossless Base Optimizations

See [`hotswap_kunlun.patch`](./hotswap_kunlun.patch) and [`redrsi_serve/base_optimizations.py`](../../../redrsi_serve/base_optimizations.py) for the exact AST-verified transformations:

| Component | Modification & Verified Speedup Lever |
| :--- | :--- |
| `sglang_kunlun/platform/srt.py` & `device.py` | Unlocks `KunlunSRTPlatform.capabilities = PlatformCapabilities(graph_capture=True)` (**`+84.1%`** decode throughput jump by enabling `XMLIR` XPU Static Decode Graph capture & replay out of the box), `get_device_uuid()`, and global `torch.Tensor.index_fill_` XPU slice fallback. |
| `sglang/srt/layers/attention/linear/gdn_backend.py` & `gdn_triton.py` | Dispatches Gated DeltaNet (`GDN`) decode directly to native C++ `kunlun_ops.causal_conv1d_update` (`0` D2H syncs, `-660` eager kernel launches/token across 30 GDN layers) + `kunlun_ops.fused_recurrent_gated_delta_rule_packed_decode` with cached `(A_log.float(), dt_bias)` static weights (`-60` kernels/token), and `extend` to C++ `kunlun_ops.chunk_gated_delta_rule`. |
| `sglang/srt/layers/attention/qwen_sparse_attn_backend.py` & `qsa/mqa.py` | Eliminates `1.3 GB/token` dead FP32 `zeros_like` masks in `_forward_paged_attention`, runs QSA Indexer & paged decode scoring on Kunlun BF16 XBLAS matrix units (`torch.bmm` / `torch.matmul`, **`+65.6%`**), and caches out-of-graph `_update_qsa_cuda_graph_metadata` ring offsets. |
| `sglang/srt/layers/hyperconnection.py` & `sglang_kunlun/.../layernorm.py` | Pre-scales `(1/hc)` down & inject weights, fuses residual injection into `torch.addcmul`, disables TorchDynamo wrapper overhead (`-240+` XPU kernels/token across 80 HC mixers), and binds `GemmaRMSNorm` & MoE `moe_post` cleanly to C++ `kunlun_ops`. |
| `sglang/srt/arg_groups/model_overrides/qwen4_exp.py` & `kunlun_pools.py` | Keeps `Qwen4` `PLE` N-gram tables HBM-resident on 96GB P800 OAM (`0` PCIe host-gather stalls under `TP>=2`) and hoists 4D zero-copy `kunlun_ops.reshape_and_cache` at module scope. |
| `sglang/srt/managers/scheduler.py` & `layers/sampler.py` | Backlog-aware prefill admission (`2×` faster batch ramp) + zero-allocation greedy `argmax` fast-path + in-place `ReqToTokenPool` / `GraphSharedOutput` HBM hot expansion. |

## 4. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: CLI one-click preparation (snapshots installed sglang + sglang_kunlun & applies Day-0 Kunlun optimizations)
./redrsi-serve prepare-engine --backend kunlun --target ./workspace/kunlun-sglang-hotswap

# Start autonomous optimization from the pre-accelerated hot-swap base (auto-detected via xpu-smi)
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/kunlun-sglang-hotswap --engine-kind sglang

# Or serve standalone immediately at high throughput without running an RSI search loop:
MODEL_PATH=/path/to/model TARGET_ENGINE_DIR=./workspace/kunlun-sglang-hotswap \
  bash engines/hotswap-runtime/kunlun-sglang-hotswap/launch_hotswap_server.sh --tp-size 2 --dp-size 4
```

*(For controlled academic ablations starting from an un-tuned stock baseline, pass `--minimal-base` to `prepare-engine` and `--minimal-baseline` to `start`.)*
