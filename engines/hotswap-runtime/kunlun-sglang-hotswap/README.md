# RSI-Adapted SGLang Hot-Swap Base Engine for Kunlunxin XPU (`kunlun-sglang-hotswap`)

[中文说明](./README_zh.md)

This package provides the RSI-adapted hot-swap serving engine for **Baidu Kunlunxin XPU (`P800` / `P800 OAM`, 96 GiB)** running **SGLang + `sglang-kunlun`** (`torch_xmlir` + `xcudart` shim + `BKCL` collectives). It enables RedRSI-Serve's full multi-tier hot-swap pipeline (`Tier-1` live policy refresh, `Tier-2` out-of-graph symbol hot-rebinding with boot XPU decode graph preservation, and `Tier-3` cached worktree reload) out of the box.

## 1. Runtime Architecture on Kunlunxin P800

On Kunlunxin `P800` pods, devices are managed by `xpu-smi` (`/dev/xpuctrl`, `XPU_VISIBLE_DEVICES`) and exposed to SGLang through `torch_xmlir`, `xcudart`, and the `sglang_kunlun` out-of-tree plugin (`attention_backend="kunlun"`). RedRSI-Serve detects `vendor=kunlun` automatically, cleans conflicting container NVIDIA `/usr/local/cuda` library paths so `xcudart` binds cleanly, enables `XMLIR_FORCE_USE_XPU_GRAPH=1` + `XMLIR_ENABLE_FAST_FC=1`, and chain-loads `sglang_kunlun`'s `sitecustomize.py` alongside `install_sglang_hot_hook()`.

## 2. Public Base-Engine Starting Point

- **Public Upstream Repositories**: [`sgl-project/sglang`](https://github.com/sgl-project/sglang.git) + `sglang-kunlun` plugin (`sglang_kunlun`)
- **License**: Apache-2.0 (public upstream code + RedRSI-Serve open-source hot-swap patch & hooks)

## 3. Modifications Relative to Public SGLang (`sglang-kunlun`)

See [`hotswap_kunlun.patch`](./hotswap_kunlun.patch) for the exact reference diff:

| Component | Modification |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | Adds `ReqToTokenPool.orsi_expand_in_place()` for `<5ms` in-place HBM resize of `req_to_token` / `req_generation` (`0s` weight reload). |
| `python/sglang/srt/model_executor/graph_shared_output.py` | Adds `GraphSharedOutput.orsi_expand_in_place()` so `cuda_graph_max_bs_decode` hot-swaps expand shared logits buffers cleanly. |
| `redrsi_serve/sglang_hot_hook.py` & chained `sitecustomize.py` | Chain-loads `sglang-kunlun` OOT platform hooks, binds all-rank ZMQ hot-swap control, and preserves boot-captured `XMLIR` XPU decode graphs in-place during `Tier-2` hot swaps to prevent `torch_xmlir`/`BKCL` graph-memory corruption. |

## 4. One-Click Setup & End-to-End RSI Flow

```bash
# Option A: CLI one-click preparation (auto-snapshots installed sglang + sglang_kunlun on offline pods)
./redrsi-serve prepare-engine --backend kunlun --target ./workspace/kunlun-sglang-hotswap

# Start autonomous optimization (Kunlunxin P800 vendor is auto-detected via xpu-smi)
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/kunlun-sglang-hotswap --engine-kind sglang

# Option B: direct installer script
bash engines/hotswap-runtime/kunlun-sglang-hotswap/install_hotswap_engine.sh ./workspace/kunlun-sglang-hotswap
```

## 5. Kunlunxin P800 Specific Notes

- **Detection & Environment**: Auto-detected via `xpu-smi` (invoked with cleared `LD_LIBRARY_PATH`), `/dev/xpuctrl`, and `XPU_VISIBLE_DEVICES`. `native_environment()` automatically preserves `XPU_*` / `CXPU_*` / `XMLIR_*` / `BKCL_*` environment variables and `xcudart` / `torch_xmlir` library paths across SSH sessions.
- **XPU Decode Graph Preservation**: `XMLIR_FORCE_USE_XPU_GRAPH=1` captures static XPU decode graphs at startup for major decode speedups; during `Tier-2` `hot_code` swaps, RedRSI-Serve preserves the boot-captured XPU decode graph in-place (`kunlun_decode_graph_preserved`) while allowing out-of-graph metadata/scheduler hot-swaps and `Tier-3` cached reloads for in-graph kernel changes.
