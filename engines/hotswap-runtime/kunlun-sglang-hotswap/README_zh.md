# 面向昆仑芯 XPU（P800）的支持三层热更新 SGLang 基础引擎 (`kunlun-sglang-hotswap`)

[English README](./README.md)

本目录是 RedRSI-Serve 针对 **昆仑芯 XPU（`P800` / `P800 OAM`，单卡 96 GiB）** 的 RSI 热更新基础引擎（基于 **SGLang + `sglang-kunlun`**、`torch_xmlir`、`xcudart` 与 `BKCL` 集合通信），开箱支持 `Tier-1`（秒级策略热刷新）、`Tier-2`（保留启动期 XPU 静态解码图的原地符号热绑定与回滚）与 `Tier-3`（工作树缓存快速重载）全流程。

## 1. 昆仑芯 P800 运行时架构适配

在昆仑芯 `P800` 容器环境中，设备由 `xpu-smi`（`/dev/xpuctrl`、`XPU_VISIBLE_DEVICES`）管理，并通过 `torch_xmlir`、`xcudart` 兼容层与 `sglang_kunlun` 插件接入 SGLang（`attention_backend="kunlun"`）。RedRSI-Serve 会自动识别 `vendor=kunlun`、剥离容器内可能与 `xcudart` 冲突的 `/usr/local/cuda` 动态库路径、默认启用 `XMLIR_FORCE_USE_XPU_GRAPH=1` 与 `XMLIR_ENABLE_FAST_FC=1` 静态图及快速算子路径，并在热更新 `sitecustomize.py` 中自动链式加载 `sglang_kunlun` 平台注册钩子。

## 2. 公开版基础引擎起点

- **公开上游仓库**：[`sgl-project/sglang`](https://github.com/sgl-project/sglang.git) + `sglang-kunlun` 插件（`sglang_kunlun`）
- **开源协议**：Apache-2.0（公开上游代码 + RedRSI-Serve 热更新补丁与运行时 Hook）

## 3. 相对公开版 SGLang（`sglang-kunlun`）的修改内容

完整参考补丁见 [`hotswap_kunlun.patch`](./hotswap_kunlun.patch)：

| 组件 | 修改内容 |
| :--- | :--- |
| `python/sglang/srt/mem_cache/memory_pool.py` | 新增 `ReqToTokenPool.orsi_expand_in_place()`，显存中原地扩容（`<5ms`，0 秒权重重载）。 |
| `python/sglang/srt/model_executor/graph_shared_output.py` | 新增 `GraphSharedOutput.orsi_expand_in_place()`，热调整 `cuda_graph_max_bs_decode` 时原地扩展共享 logits 缓冲。 |
| `redrsi_serve/sglang_hot_hook.py` & 链式 `sitecustomize.py` | 链式加载 `sglang-kunlun` 平台钩子，注册全 Rank ZMQ 热更新控制通道；在 `Tier-2` 代码热切换时原地保留启动期捕获的 `XMLIR` XPU 静态解码图，避免二次销毁重捕引发 `torch_xmlir`/`BKCL` 图显存损坏。 |

## 4. 一键准备与启动 RedRSI-Serve 全流程

```bash
# 方式一：CLI 一键准备（离线节点自动快照当前环境已安装的 sglang + sglang_kunlun）
./redrsi-serve prepare-engine --backend kunlun --target ./workspace/kunlun-sglang-hotswap

# 一键启动自进化优化（engine-kind 为 sglang，昆仑芯 P800 由 xpu-smi 自动识别）
./redrsi-serve start --model /path/to/model \
  --engine-src ./workspace/kunlun-sglang-hotswap --engine-kind sglang

# 方式二：直接执行安装脚本
bash engines/hotswap-runtime/kunlun-sglang-hotswap/install_hotswap_engine.sh ./workspace/kunlun-sglang-hotswap
```

## 5. 昆仑芯 P800 专项说明

- **自动识别与环境恢复**：通过清空 `LD_LIBRARY_PATH` 调用 `xpu-smi`、检查 `/dev/xpuctrl` 及 `XPU_VISIBLE_DEVICES` 自动识别；`native_environment()` 自动跨 SSH 会话保留 `XPU_*` / `CXPU_*` / `XMLIR_*` / `BKCL_*` 环境变量及 `xcudart` / `torch_xmlir` 动态库目录。
- **启动期 XPU 静态解码图保护**：`XMLIR_FORCE_USE_XPU_GRAPH=1` 在启动期捕获多档 XPU 静态解码图可大幅提升解码吞吐；`Tier-2` 热更新期间原地保留已捕获静态图（`kunlun_decode_graph_preserved`），图外元数据/调度修改秒级热生效，图内算子修改自动路由至 `Tier-3` 重载验证。
