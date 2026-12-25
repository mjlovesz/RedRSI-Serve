"""Zero-GPU Interactive Demo Generator for RedRSI-Serve (`redrsi_serve/demo.py`).

Generates a realistic multi-agent run state in `./runs/demo-8xH800-sglang` (and links `./runs/latest`)
so users can immediately preview both the Bilingual Terminal TUI (`EN` / `中文`) and Web Observatory
on any laptop without GPUs before connecting a live serving cluster.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict


def create_demo_run(runs_root: pathlib.Path) -> pathlib.Path:
    run_dir = (runs_root / "demo-8xH800-sglang").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    t0 = now - 1680.0

    board_payload: Dict[str, Any] = {
        "version": "1.0.0",
        "status": "running",
        "stop_reason": "",
        "started_ts": t0,
        "updated_ts": now,
        "wall_sec": 1680.0,
        "model_name": "Qwen-27B",
        "gpu_name": "NVIDIA H800",
        "tp_size": 8,
        "topology_summary": "8x NVIDIA H800 (80GB HBM3 · SGLang RSI-Adapted)",
        "accelerator_profile": {
            "vendor": "nvidia",
            "count": 8,
            "name": "NVIDIA H800",
            "mem_gb": 80.0,
            "arch": "sm_90a",
            "torch_cuda_arch": "9.0a",
        },
        "base_commit": "a10f4c2",
        "current_commit": "e94d81b",
        "baseline_ms": 44875.0,
        "baseline_tok_s": 1069.60,
        "current_best_ms": 9487.5,
        "current_best_tok_s": 5059.30,
        "best_probe_ms": 1412.0,
        "cumulative_speedup_pct": 373.01,
        "sol_ratio_pct": 84.6,
        "sol_stop_target_pct": 88.0,
        "consecutive_gpu_no_gain": 1,
        "roofline": {
            "gpu_model": "NVIDIA H800",
            "tp_size": 8,
            "sol_max_output_tok_s": 5980.0,
            "dominant_bound": "HBM_bandwidth_and_spec_verify",
        },
        "stage_waterfall": {
            "single_req_ttft_ms": 142.5,
            "single_req_tpot_ms": 4.86,
            "estimated_prefill_share_pct": 34.0,
            "estimated_decode_share_pct": 66.0,
            "primary_bottleneck_stage": "decode_speculative_verify_and_allreduce",
        },
        "deepseek_telemetry": {
            "model": "deepseek-chat",
            "running_reqs": 4,
            "waiting_reqs": 0,
            "max_running_reqs": 32,
            "server_gen_tok_s": 218.4,
            "kv_usage_pct": 31.2,
            "total_calls": 64,
        },
        "hardware_utilization": {
            "available": True,
            "mean_sampled_gpu_busy_pct": 68.4,
            "idle_device_sample_fraction": 0.14,
            "sample_age_sec": 1.1,
            "latest_devices": [
                {"index": i, "util_pct": 72.0 if i < 4 else 65.0, "mem_used_mb": 64200, "mem_total_mb": 81920}
                for i in range(8)
            ],
        },
        "gpu_lock": {
            "locked": True,
            "holder": "agent_kernel_attn",
            "stage": "Tier-2 Graph Hot-Swap & E2E Δp Gate",
            "target_scope": "sglang/srt/layers/attention/flashinfer_backend.py",
            "ready_queue_depth": 2,
            "gpu_busy_total_s": 652.0,
            "gpu_busy_ratio_pct": 38.8,
            "scheduler": {
                "pending_requests": 2,
                "cpu_prechecks_pending": 1,
                "no_ready_streak_sec": 0.0,
                "no_ready_total_sec": 42.5,
                "profile": {"state": "fresh", "coalesced_accepts": 5},
                "ready": [
                    {"agent_id": "agent_schedule", "class": "Tier-1 Policy Refresh", "wait_sec": 4.2, "estimated_service_sec": 18.3, "req_id": "req-37"},
                    {"agent_id": "agent_comm_compile", "class": "Tier-2 Code Hot-Swap", "wait_sec": 9.8, "estimated_service_sec": 24.5, "req_id": "req-36"},
                ],
            },
        },
        "agents": [
            {"agent_id": "agent_coordinator", "role": "global_coordinator", "state": "2/6_analyze", "detail": "Evaluating DP2xTP4 KV headroom & chunked prefill synergy", "target": "launch::dp_size,tp_size", "submissions": 8, "accepts": 2, "prompt_tokens": 112000, "completion_tokens": 18400, "llm_tok_s": 58.2, "last_think_sec": 19.4, "hot_plugged": False},
            {"agent_id": "agent_kernel_attn", "role": "kernel_attn", "state": "testing_on_gpu", "detail": "Tier-2 hot-swapping fused speculative verify mask kernel", "target": "flashinfer_backend.py", "submissions": 10, "accepts": 1, "prompt_tokens": 148000, "completion_tokens": 24100, "llm_tok_s": 61.5, "last_think_sec": 22.0, "hot_plugged": False},
            {"agent_id": "agent_spec_graph", "role": "spec_graph", "state": "3/6_implement", "detail": "Expanding CUDA Graph batch buckets [1..64] for multi-step draft verify", "target": "cuda_graph_runner.py", "submissions": 9, "accepts": 1, "prompt_tokens": 131000, "completion_tokens": 21900, "llm_tok_s": 54.7, "last_think_sec": 24.1, "hot_plugged": False},
            {"agent_id": "agent_schedule", "role": "schedule", "state": "5/6_queued_sjf", "detail": "Queued Tier-1 live policy refresh for prefill token budget (18.3s est.)", "target": "scheduler.py", "submissions": 5, "accepts": 1, "prompt_tokens": 82000, "completion_tokens": 12600, "llm_tok_s": 59.0, "last_think_sec": 16.8, "hot_plugged": True},
            {"agent_id": "agent_comm_compile", "role": "comm_compile", "state": "5/6_queued_sjf", "detail": "Queued custom NVLS symmetric all-reduce threshold patch", "target": "custom_all_reduce.py", "submissions": 4, "accepts": 0, "prompt_tokens": 64000, "completion_tokens": 9800, "llm_tok_s": 57.1, "last_think_sec": 18.2, "hot_plugged": True},
        ],
        "fleet_events": [
            {"ts": t0 + 620, "op": "-prune", "agent_id": "agent_kernel_norm", "role": "kernel_norm", "reason": "RMSNorm share dropped <2.1%"},
            {"ts": t0 + 625, "op": "+spawn", "agent_id": "agent_schedule", "role": "schedule", "reason": "Prefill queue contention rose to 28%"},
            {"ts": t0 + 980, "op": "+spawn", "agent_id": "agent_comm_compile", "role": "comm_compile", "reason": "AllReduce share rose to 24%"},
        ],
        "hotspots": [
            {"kernel": "flashinfer::BatchPrefillWithPagedKVCacheKernel", "share_pct": 29.4, "self_ms": 184.2},
            {"kernel": "sglang::speculative::verify_tree_greedy_kernel", "share_pct": 21.8, "self_ms": 136.5},
            {"kernel": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "share_pct": 18.6, "self_ms": 116.4},
            {"kernel": "fused_moe_triton_kernel_fp8_blockwise", "share_pct": 16.2, "self_ms": 101.5},
        ],
        "accepted_count": 5,
        "rejected_count": 31,
        "accepted_ledger": [
            {"seq_id": 4, "git_commit": "b41c902", "agent_id": "agent_coordinator", "role": "global_coordinator", "apply_mode": "tier3_cached", "gpu_eval_sec": 49.8, "after_tok_s": 2021.5, "speedup_pct": 89.00, "target_scope": "topology::tp4_dp2_data_parallel_attn", "hypothesis": "Restructure TP8 -> TP4xDP2 data-parallel attention via Tier-3 IPC cached weight reboot (0.8s weight attach, Δp=0.0000)", "finished_ts": t0 + 432},
            {"seq_id": 11, "git_commit": "c82e114", "agent_id": "agent_spec_graph", "role": "spec_graph", "apply_mode": "hot_graph", "gpu_eval_sec": 24.6, "after_tok_s": 3583.2, "speedup_pct": 77.25, "target_scope": "speculative::multi_step_verify_cuda_graph", "hypothesis": "Enable 3-step speculative draft-verify with Tier-2 localized CUDA Graph recapture (Δp=0.0000)", "finished_ts": t0 + 660},
            {"seq_id": 18, "git_commit": "d19a773", "agent_id": "agent_kernel_attn", "role": "kernel_attn", "apply_mode": "hot_code", "gpu_eval_sec": 22.9, "after_tok_s": 4941.6, "speedup_pct": 37.91, "target_scope": "srt/speculative/eagle_utils.py::memoize_verify_idx", "hypothesis": "Eliminate per-step GPU torch.arange allocation & host stream sync in target verification (Δp=0.0000)", "finished_ts": t0 + 894},
            {"seq_id": 27, "git_commit": "e05b340", "agent_id": "agent_schedule", "role": "schedule", "apply_mode": "hot_sched", "gpu_eval_sec": 17.8, "after_tok_s": 4995.0, "speedup_pct": 1.08, "target_scope": "scheduler::chunked_prefill_16384_token_budget", "hypothesis": "Tier-1 live policy refresh expanding chunked prefill token budget without restart (Δp=0.0000)", "finished_ts": t0 + 1310},
            {"seq_id": 34, "git_commit": "e94d81b", "agent_id": "agent_coordinator", "role": "global_coordinator", "apply_mode": "hot_sched", "gpu_eval_sec": 18.1, "after_tok_s": 5059.3, "speedup_pct": 1.29, "target_scope": "scheduler::dp_prefix_affinity_admission", "hypothesis": "Enable prefix-aware DP worker routing to eliminate cross-rank KV fragmentation (4.73x total, Δp=0.0000)", "finished_ts": t0 + 1590},
        ],
        "rejected_recent": [
            {"seq_id": 29, "agent_id": "agent_kernel_attn", "role": "kernel_attn", "apply_mode": "pre_gpu_acl", "gpu_eval_sec": 0.01, "reject_reason": "Pre-GPU Zero-Trust Block: modification outside editable engine surface rejected in 10ms"},
            {"seq_id": 31, "agent_id": "agent_spec_graph", "role": "spec_graph", "apply_mode": "golden_reject", "gpu_eval_sec": 2.10, "reject_reason": "E2E Lossless Fidelity Gate: mean Δp=0.0182 > calibrated floor 0.0025 -> instant atomic rollback"},
            {"seq_id": 35, "agent_id": "agent_comm_compile", "role": "comm_compile", "apply_mode": "hot_code", "gpu_eval_sec": 19.40, "reject_reason": "Throughput 5012.4 tok/s (-0.93% vs 5059.3 frontier) -> transactional symbol revert"},
        ],
        "workflow_evolution": {
            "generation": 4,
            "default_mode": "adaptive_dual_loop",
            "dead_symbols": ["srt/layers/layernorm.py::unused_fp32_fallback", "srt/models/qwen3.py::legacy_eager_attn"],
        },
    }

    (run_dir / "shared_board.json").write_text(json.dumps(board_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "workflow_evolution_state.json").write_text(
        json.dumps(board_payload["workflow_evolution"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "daemon.log").write_text(
        "\n".join([
            "[RedRSI-Serve] Baseline locked: 1069.60 tok/s (E2E golden reference frozen, Δp floor calibrated)",
            "[TaskScheduler] Dispatched #4 (Tier-3 Cached Reboot: 0.79s IPC weight attach) -> ACCEPTED 2021.5 tok/s (1.89x)",
            "[InnerEvolution] Bottleneck shifted away from RMSNorm -> pruned kernel_norm (-), spawned schedule (+) & comm_compile (+)",
            "[TaskScheduler] Dispatched #11 (Tier-2 Graph Hot-Swap: 24.6s) -> ACCEPTED 3583.2 tok/s (3.35x, Δp=0.0000)",
            "[TaskScheduler] Dispatched #18 (Tier-2 Code Hot-Swap: 22.9s) -> ACCEPTED 4941.6 tok/s (4.62x, Δp=0.0000)",
            "[FidelityGate] Blocked #31 in 2.1s (Δp=0.0182 exceeded lossless threshold) -> atomic symbol rollback complete",
            "[TaskScheduler] Dispatched #34 (Tier-1 Policy Live Refresh: 18.1s) -> ACCEPTED 5059.3 tok/s (4.73x, Δp=0.0000)",
        ]) + "\n",
        encoding="utf-8",
    )

    # ott6: Seed a sample per-round analyze conversation so the 0-GPU Web demo can render the transcript tab.
    # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
    _seed_demo_conversation(run_dir, t0)

    latest = runs_root / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir)
    except OSError:
        pass
    return run_dir


# ott6: Writes a synthetic analyze_conversation.json/.md under the demo run dir (留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。)
def _seed_demo_conversation(run_dir: pathlib.Path, t0: float) -> None:
    """ott6: Seed demo nested_workflows/agent_coordinator/round_001 conversation artifacts.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    conv_dir = pathlib.Path(run_dir) / "nested_workflows" / "agent_coordinator" / "round_001"
    conv_dir.mkdir(parents=True, exist_ok=True)
    inv_sys = "You are RedRSI-Serve's Bounded Investigative Coding Agent. Never guess blindly: inspect actual code/config/waterfall first."
    inv_user = "## Specialist Role `global_coordinator` Investigation Context\n```json\n{\"round\": 1, \"step\": 1, \"budget\": {\"current_step\": 1, \"soft_limit_steps\": 5}}\n```"
    inv_raw = json.dumps({"action": "tool", "tool": "read_file_range", "args": {"path": "python/sglang/srt/managers/scheduler.py", "start_line": 1, "end_line": 80}})
    ana_sys = "You are RedRSI-Serve Specialist `agent_coordinator` (role=`global_coordinator`) executing Workflow Step 2/6: Analyze. Output a single JSON object."
    ana_user = "## Investigation Report\n```json\n{\"decision\": {\"action\": \"propose_candidate\", \"summary\": \"Enable prefix-aware DP worker routing to eliminate cross-rank KV fragmentation\"}}\n```"
    ana_obj = {
        "summary": "Enable prefix-aware DP worker routing to eliminate cross-rank KV fragmentation",
        "target_scope": "scheduler::dp_prefix_affinity_admission",
        "inspect_targets": [{"file": "python/sglang/srt/managers/scheduler.py", "symbol": "Scheduler"}],
        "fleet_actions": [],
    }
    ana_raw = json.dumps(ana_obj, ensure_ascii=False)
    data = {
        "schema_version": 1,
        "kind": "analyze_conversation",
        "agent_id": "agent_coordinator",
        "role": "global_coordinator",
        "round": 1,
        "status": "completed",
        "started_ts": t0 + 1560.0,
        "updated_ts": t0 + 1572.0,
        "turns": [
            {
                "turn": 1,
                "phase": "investigate",
                "call_id": "demo-inv-0001",
                "ts": t0 + 1561.0,
                "elapsed_s": 3.42,
                "tok_s": 61.2,
                "system_prompt": inv_sys,
                "user_prompt": inv_user,
                "messages": [{"role": "system", "content": inv_sys}, {"role": "user", "content": inv_user}],
                "attempts": [{
                    "attempt": 1,
                    "messages": [{"role": "system", "content": inv_sys}, {"role": "user", "content": inv_user}],
                    "raw_content": inv_raw,
                    "reasoning_content": "",
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 4200, "completion_tokens": 82},
                    "error": "",
                    "accepted": True,
                    "elapsed_s": 3.42,
                    "tok_s": 61.2,
                }],
                "raw_response": inv_raw,
                "parsed_reply": {"action": "tool", "tool": "read_file_range", "args": {"path": "python/sglang/srt/managers/scheduler.py", "start_line": 1, "end_line": 80}},
                "tool": {
                    "step": 1,
                    "tool": "read_file_range",
                    "args": {"path": "python/sglang/srt/managers/scheduler.py", "start_line": 1, "end_line": 80},
                    "ok": True,
                    "novel_info": True,
                    "output": "{\"ok\": true, \"path\": \"python/sglang/srt/managers/scheduler.py\", \"content\": \"class Scheduler:  # demo snippet\"}",
                    "output_truncated": False,
                    "output_chars": 86,
                },
            },
            {
                "turn": 2,
                "phase": "analyze",
                "call_id": "demo-ana-0002",
                "ts": t0 + 1568.0,
                "elapsed_s": 4.18,
                "tok_s": 58.6,
                "system_prompt": ana_sys,
                "user_prompt": ana_user,
                "messages": [{"role": "system", "content": ana_sys}, {"role": "user", "content": ana_user}],
                "attempts": [{
                    "attempt": 1,
                    "messages": [{"role": "system", "content": ana_sys}, {"role": "user", "content": ana_user}],
                    "raw_content": ana_raw,
                    "reasoning_content": "",
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 5100, "completion_tokens": 146},
                    "error": "",
                    "accepted": True,
                    "elapsed_s": 4.18,
                    "tok_s": 58.6,
                }],
                "raw_response": ana_raw,
                "parsed_reply": ana_obj,
                "tool": None,
            },
        ],
    }
    (conv_dir / "analyze_conversation.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    md = "\n".join([
        "# Analyze Conversation — agent_coordinator / round 1",
        "",
        "- Role: `global_coordinator`",
        "- Status: `completed`",
        "- Turns: 2",
        "",
        "## Turn 1 · `investigate` · 3.42s · 61.2 tok/s",
        "### System Prompt",
        "~~~text",
        inv_sys,
        "~~~",
        "### User Prompt",
        "~~~text",
        inv_user,
        "~~~",
        "### Attempt 1",
        "~~~text",
        inv_raw,
        "~~~",
        "",
        "## Turn 2 · `analyze` · 4.18s · 58.6 tok/s",
        "### System Prompt",
        "~~~text",
        ana_sys,
        "~~~",
        "### User Prompt",
        "~~~text",
        ana_user,
        "~~~",
        "### Attempt 1",
        "~~~text",
        ana_raw,
        "~~~",
        "### Parsed Reply",
        "~~~json",
        json.dumps(ana_obj, ensure_ascii=False, indent=2),
        "~~~",
        "",
    ])
    (conv_dir / "analyze_conversation.md").write_text(md, encoding="utf-8")
