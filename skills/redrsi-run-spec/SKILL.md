---
name: redrsi-run-spec
description: 准备、确认并启动红藤 RunSpec 1.3 的固定 C 调优运行。
---

# 红藤 RunSpec 1.3 启动

当用户要求按冻结的 SLO 合同运行红藤 / RedRSI 时使用本技能。这是给智能体的操作流程。
`docs/RUN_SPEC.md` 是字段约定参考，本身不是执行指令。

**先确认边界：**

- RunSpec 是冻结的 JSON 数据，不是说明文字。命令行通过 `--run-spec` 读取这个文件。
- 命令行没有交互式确认提示。**必须由智能体** 把摘要给用户看，并等用户明确同意后再调用
  `start`。
- 启动后不得修改 RunSpec。C、Q、负载、资源或样本数发生变化，就是新一轮运行，需要新的
  RunSpec 和新的运行目录。
- 用户要求受 SLO 约束的运行方案时，不要使用旧的纯命令行参数启动方式。

## 1. 检查环境

先做常规预检：

```bash
./redrsi-serve doctor --json --check-api
```

记录引擎类型、模型路径、实际服务宽度和加速器状态。如果缺少模型路径、引擎配置或 API，
停下来，只向用户询问缺少的部分。

## 2. 收集参数并选择 C

以下内容无法安全推断，需要询问用户：

- `slo.watermark`：`p50_ttft_ms` 和 `avg_tpot_ms`（均为正数，单位毫秒）
- `workload`：`isl`、`osl`、`ignore_eos`、`workload_mode`；`cache_policy` 非默认时也要问
- 资源范围与 `expected_serving_width`
- 可选的固定 `qps_per_card_min` 参考值；没有时，用已有容量测量或保守试点，不要凭空造目标
- 只有用户要求修改时才改 `gates` 和 `budget`；否则用 `examples/run_spec.example.json` 中的
  已说明默认值

`client_concurrency` 是**我们为这一轮运行选定的 C**，不是盲目由用户给定的数字。它属于
外层流程的选择，本技能负责把它记录下来。初始估算如下：

```text
L_target_s = (p50_ttft_limit_ms + (OSL - 1) * avg_tpot_limit_ms) / 1000
C_start    = ceil(qps_per_card_min * serving_width * L_target_s)
N_default  = 5 * C_start
```

没有 `qps_per_card_min` 时，如果存在既往容量测量就用它；否则先向用户确认，再选一个保守的
探索用 C。`C_start` 只是起点，不是已经证明的最佳值。不要拿闭环的 `N/T` 去假设它就是
目标的 Q。

**选择 C 之前先查外层证据。** 查找同一模型、量化、硬件/拓扑和负载下已有的有效容量报告
或容量测试。用它的已交付或已确认 QPS 和时延余量来选择下一轮的 C；只有留出复核后的
`delivered_qps` 可以当作交付结论。没有证据时，要明确说明公式给出的只是初始 C，不是
最佳 C。当前 `redrsi_serve.outer_capacity` 只校验 `CapacityPlan` 的窗口摘要并搜索固定 C
下的 Q；它不负责发压，也不负责自动选择最佳 C。外层容量测试由外部测试工程执行。没有另行
指定时，默认使用 AIPerf；本仓库不包含 AIPerf 发压程序。

## 2.1 复用已有经验（可选）

经验来源不限于 RedRSI 的跨 campaign 记录：可以是用户在当前会话里直接讲的人工调优经验、
其他模型/团队的经验、厂商或 CANNBot 知识，也可以是历史 run 的 `stage_report.json`、accepted
ledger、launch 配置，或 `distilled_scoped_experience.md` / 已批准的经验载体。用户没跑过 RSI 时
不需要造一个生产文件，直接在会话里说明即可。经验只用于选择起点，不进入本轮内层的
EvidencePack、SLO 或 gates。

`distilled_scoped_experience.md` 是 `run_outer_audit()` 从单次 run 的 accepted ledger 生成的可选
Markdown 摘要（主要是 `target_scope` / prerequisite / mechanism / speedup），不是稳定输入协议，
也没有经过验证的 schema；它通常缺少完整的 launch 值、引擎版本、量化、拓扑、C/SLO，也不代表
跨 campaign 复现。把它当索引入口，需要时回到 `shared_board.json`、被采纳的配置或向用户确认；
不要把其中的 `Verified Final Speedup` 当作适用当前模型/工作点的证明。

1. **先核对适用范围**：engine（含版本）、模型、量化、加速器/拓扑、负载、C 和 SLO 是否与
   本轮一致。同 scenario 下经过复现的经验才可作为高置信依据；跨模型、跨版本或只出现过
   一次的经验只能作为候选范围或方向，不能声称已经验证适用于当前模型。
2. **高置信经验可作为 warm-start baseline**：把筛选后的配置通过 `--launch-json` 传入。
   baseline 可以很高，它只是本轮比较的入口，不要求是原生默认配置；该配置不计作内层的一次
   ADOPT，`time_to_first_adopt` 从该 baseline 之后开始。需要尽量复现人工配置而不要叠加
   RedRSI 内置默认优化时，可额外传 `--minimal-baseline`；环境参数用 `--engine-env-json`。
3. **低置信经验不要直接固化**：跨模型、跨版本或尚未在该模型上验证的经验，只用于分析候选
   方向和参数范围；在没有当前模型证据前，不要把某个值直接当作 `--launch-json` baseline。
   如经验只指向某些专家方向，可考虑 `--initial-roles`，但不要把它描述成已证明有效的参数。
4. **传参前按当前版本校验**：确认候选 key/type 存在于当前引擎的 CLI schema（`--help` /
   `valid_launch_flags_schema`），不要照搬旧版本 flag。`--launch-json` 是 JSON 对象，直接合并到
   初始 launch config；不合法或无法识别的 key 可能导致启动失败。与 `--run-spec` 同时使用时，
   不要另传冲突的 `--speed-*`、`--workload-mode` 或预算参数；如覆盖 admission cap
   （`max_running_requests` / `max_num_seqs`），须与 `operating_point.admission_per_replica`
   一致，服务宽度仍须匹配 `expected_serving_width`。
5. **在启动摘要里写明来源**：是否使用了历史经验、来自哪个 run/载体、适用条件、confidence。
   明确区分“人工 warm-start baseline”和“RSI 本轮找到的收益”；不要修改 `run_spec.json`、
   RunSpec、SLO、gates 或 `operating_point`。如果无法确认适用性，就不要预置为 baseline。

## 3. 生成并校验 JSON

生成符合 RunSpec 1.3 结构的 JSON。最小骨架如下：

```json
{
  "spec_version": "1.3",
  "slo": {
    "watermark": {"p50_ttft_ms": 420, "avg_tpot_ms": 12},
    "qps_per_card_min": 0.3
  },
  "workload": {
    "isl": 13500,
    "osl": 720,
    "ignore_eos": true,
    "workload_mode": "online"
  },
  "operating_point": {
    "client_concurrency": 33,
    "admission_per_replica": 33,
    "requests": 165,
    "expected_serving_width": 12
  },
  "gates": {
    "gain_multiplier": 2.0,
    "drift_floor_pct": 3.0,
    "track_regression_cap_pct": 25.0,
    "drift_backstop_trials": 100
  },
  "budget": {
    "wall_minutes": 480,
    "max_no_adopt": 25,
    "max_invalid_retries": 2
  }
}
```

不要把示例数字当成事实；替换成本轮的实际值。展示给用户之前先校验：

```bash
PYTHONPATH=. python3 -c \
  'from redrsi_serve.run_spec import load_run_spec; load_run_spec("PATH_TO_RUN_SPEC.json")'
```

校验失败就展示确切错误并与用户一起修正 JSON；不要绕过校验。

## 4. 执行前确认

启动前，用一张简表至少展示：

- C、N、W、每副本准入
- 两个水位线上限以及 ISL / OSL / 负载模式
- 预算 / 墙钟时间以及任何非默认门禁
- 计划的运行目录和确切命令

说明 RunSpec 会在本次运行中冻结。**等待用户明确确认。** 用户修改任何值后，重新生成并
校验 JSON，然后再次征求确认。

## 5. 启动并监控

确认后，使用常规引擎启动参数，并附上冻结的文件：

```bash
./redrsi-serve start --model "$MODEL_PATH" --engine-kind auto --engine-src auto \
  --run-spec "$RUN_SPEC_PATH" --daemon
```

不要在传入 RunSpec 的同时再传会冲突的 `--speed-concurrency`、`--speed-requests`、
`--speed-input-len`、`--speed-output-len`、`--workload-mode` 或预算参数；这些值由
RunSpec 自己决定。按 `AGENTS.md` 中的常规监控流程查看实际运行目录和
`runs/latest/shared_board.json`。

不要修改运行目录里的 `run_spec.json`。`--resume-dir` 只用于原来的工作点。运行结束后，
读取 `stage_report.json`（`internal_feasible`、`promotion_blocked`、`champion_commit`、
各项计数）并向用户汇报。

## 6. 内层结束之后：外部测试工程做固定 C 的 Q 探索

固定 C 的 Q 探索和验收**不是**内层启动前的步骤，也不在确认和启动之间。要等内层产出
`stage_report.json` 和可复现候选之后，在外部测试工程里做：

1. 外部测试工程拿到候选版本、StageReport、CapacityPlan 和同一水位线。`StageReport`
   的 `capacity_frontier` 给出入口、冠军和最多两个非支配的闭环可行候选（支配判定复用
   OperatingPoint 的 `g` / `eps` 作噪声容差）；它们是候选筛选证据，不是 Q 结果。按
   `CapacityPlan.shortlist` 选定并冻结后，逐个重新部署；
   储备候选先做同点三窗复核。默认使用 AIPerf（或合同指定的工具）做开放到达测量。
   本仓库的 `redrsi_serve.outer_capacity` 只审核已经测好的窗口摘要并生成
   `CapacityReport`，并不发压，也不负责自动搜索 C。
2. 对固定 C、固定版本的候选做 Q 搜索：按 CapacityPlan 的阶段样本数、稳定窗口判据、两个
   独立窗口和留出复核进行检查。`next_capacity_probe(plan, observations)` 给出的是下一个
   Q，不是 C；每个 Q 的结论由 `confirm_capacity_point` / `build_capacity_report` 汇总。
3. 根据容量报告，才决定继续查 Q、保留这个 C，或另开下一轮 C（新 RunSpec、新运行目录、
   重新锁基线）。不要在内层还在跑或还没有留下确认证据时写下一个 CapacityReport。
4. 外层结果不回写内层 RunSpec、门槛、冠军或采纳账本；它属于外层容量证据。

C 的初次选择依据（已有容量报告、容量测试或初始估算）见第 2 节；有外部容量证据时，
C 的调整规则也属于这个外层循环，不属于本技能的内层执行步骤。
