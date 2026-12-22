# 面向昆仑芯 XPU（P800）的预加速热更新 SGLang 基础引擎 (`kunlun-sglang-hotswap`)

[English README](./README.md)

本目录提供 RedRSI-Serve 针对 **昆仑芯 XPU（`P800` / `P800 OAM`，单卡 96 GiB）** 的 **预加速热更新基础引擎**（基于 **SGLang + `sglang-kunlun`**、`torch_xmlir`、`xcudart` 与 `BKCL` 集合通信）。除完整支持 `Tier-1`（秒级策略热刷新）、`Tier-2`（保留启动期 XPU 静态解码图的原地符号热绑定与回滚）与 `Tier-3`（工作树缓存快速重载）外，**默认预集成了经真机验证的昆仑芯 C++ 底层算子桥接与 XPU 静态图无损加速基底**，用户开箱启动即可直接获得高吞吐推理性能。

## 1. 昆仑芯 P800 运行时架构与智能并行拓扑

在昆仑芯 `P800` 容器环境中，设备由 `xpu-smi`（`/dev/xpuctrl`、`XPU_VISIBLE_DEVICES`）管理，并通过 `torch_xmlir`、`xcudart` 兼容层与 `sglang_kunlun` 插件接入 SGLang（`attention_backend="kunlun"`）。RedRSI-Serve 会自动识别 `vendor=kunlun`、剥离容器内与 `xcudart` 冲突的 `/usr/local/cuda` 路径、默认启用 `XMLIR_FORCE_USE_XPU_GRAPH=1` + `XMLIR_ENABLE_FAST_FC=1` + 连续解码步 `num_continuous_decode_steps=8`，并自动按模型权重体积与 96GB HBM 容量计算最优 **`TP_min × DP_max` 多副本并行拓扑**（例如在 `8× 96GB P800` 上为 35B MoE+PLE 模型自动选择 `TP=2 × DP=4` 兼顾 PLE 全显存常驻与低通信开销，为 4B–7B 模型自动选择 `TP=1 × DP=8` 零跨卡通信）。

## 2. 公开版基础引擎起点

- **公开上游仓库**：[`sgl-project/sglang`](https://github.com/sgl-project/sglang.git) + `sglang-kunlun` 插件（`sglang_kunlun`）
- **开源协议**：Apache-2.0（公开上游代码 + RedRSI-Serve 热更新与无损性能优化补丁）

## 3. 预集成的热更新与 Day-0 无损加速基底

完整参考补丁与 AST 安全变换器见 [`hotswap_kunlun.patch`](./hotswap_kunlun.patch) 及 [`redrsi_serve/base_optimizations.py`](../../../redrsi_serve/base_optimizations.py)：

| 组件 | 相对公开版基础引擎的二次开发与无损加速内容 |
| :--- | :--- |
| `sglang_kunlun/platform/srt.py` & `device.py` | 开箱解锁 `KunlunSRTPlatform.capabilities = PlatformCapabilities(graph_capture=True)`（修复上游 `graph_capture=False` 导致静态图失效的问题，**单项解码提速 `+84.1%`**），补齐 `get_device_uuid()` 与全局 `torch.Tensor.index_fill_` XPU 切片回退。 |
| `sglang/srt/layers/attention/linear/gdn_backend.py` & `gdn_triton.py` | 将 30 层 Gated DeltaNet（`GDN`）解码卷积直接派发至原生 C++ `kunlun_ops.causal_conv1d_update`（零 D2H 同步，每步消除 `~660` 次逐算子启动）与 `kunlun_ops.fused_recurrent_gated_delta_rule_packed_decode`（缓存 `(A_log.float(), dt_bias)` 静态权重，每步再省 `60` 个转型核），Prefill 派发至 C++ `kunlun_ops.chunk_gated_delta_rule`。 |
| `sglang/srt/layers/attention/qwen_sparse_attn_backend.py` & `qsa/mqa.py` | 消除 `_forward_paged_attention` 每 Token `1.3 GB` 冗余 FP32 `zeros_like` 死掩码带宽，将 QSA Indexer 与分页解码矩阵乘切换至昆仑芯 BF16 XBLAS 矩阵单元（`torch.bmm` / `torch.matmul`，**提速 `+65.6%`**），并缓存图外 `_update_qsa_cuda_graph_metadata` 环形偏移张量。 |
| `sglang/srt/layers/hyperconnection.py` & `sglang_kunlun/.../layernorm.py` | 预缩放 `(1/hc)` 混合/注入权重、将残差注入融合为单次 `torch.addcmul` 并关闭 `torch_xmlir` 下冗余 Dynamo 包装（80 处 HC 混合器每步减少 `240+` 次 XPU 核函数启动），桥接 C++ `kunlun_ops.gemma_rmsnorm` 及无覆盖 `moe_post`。 |
| `sglang/srt/arg_groups/model_overrides/qwen4_exp.py` & `kunlun_pools.py` | 在 96GB P800 上默认保持 `Qwen4` `PLE` 词表全显存常驻（免除 PCIe 主机内存卸载阻塞），并将 4D 零拷贝 `kunlun_ops.reshape_and_cache` 提升至模块级缓存。 |
| `sglang/srt/managers/scheduler.py` & `layers/sampler.py` | 积压感知 Prefill 连续批准入（批容量爬升提速 `2×`）、贪心解码 `argmax` 零分配快速路径，以及 `ReqToTokenPool` / `GraphSharedOutput` 显存原地热扩容。 |

## 4. 一键准备、直接部署或启动 RedRSI-Serve 自进化

```bash
# 1. CLI 一键准备（自动快照当前容器 sglang + sglang_kunlun 并注入热更新与昆仑芯 Day-0 无损加速基底）
./redrsi-serve prepare-engine --backend kunlun --target ./workspace/kunlun-sglang-hotswap

# 2A. 在高吞吐基底之上继续启动 RedRSI-Serve 多智能体自进化优化
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/kunlun-sglang-hotswap --engine-kind sglang

# 2B. 或无需大模型 API Key，直接以高吞吐独立推理服务启动（推荐 8×P800 下 35B 用 TP=2 DP=4，4B~7B 用 TP=1 DP=8）
MODEL_PATH=/path/to/model TARGET_ENGINE_DIR=./workspace/kunlun-sglang-hotswap \
  bash engines/hotswap-runtime/kunlun-sglang-hotswap/launch_hotswap_server.sh --tp-size 2 --dp-size 4
```

*（注：如需开展受控学术对比、从零调优的纯上游原生 `1.00×` 基线起跑，可在 `prepare-engine` 时加 `--minimal-base` 并在 `start` 时加 `--minimal-baseline`。）*
