"""ott6-modified: Zero-GPU Interactive Demo Generator for RedRSI-Serve (`redrsi_serve/demo.py`).

Generates a realistic multi-agent run state in `./runs/demo-8xH800-sglang` (and links `./runs/latest`)
so users can immediately preview both the Bilingual Terminal TUI (`EN` / `中文`) and Web Observatory
on any laptop without GPUs before connecting a live serving cluster.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict

# ott6: 新增导入：生成演示用分析报告/诊断计划/任务笔记并嵌入 UI 载荷。
from redrsi_serve.analysis_artifacts import (
    compact_analysis_for_ui,
    ensure_baseline_report,
    load_analysis_artifacts,
    record_analysis_plan,
    record_investigation_report,
    record_round_outcome,
    record_stagnation_diagnosis,
)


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

    # --- ott6: 持久化演示用 analysis_report / analysis_plan / task_notes，并嵌入 compact analysis 供 TUI/Web 展示 ---
    (run_dir / "task_notes.json").write_text(json.dumps({
        "confirmed_facts": [
            "Prefill attention and MTP speculative verification dominate the 8x H800 critical path.",
            "TP8 -> TP4xDP2 data-parallel attention removed cross-rank KV fragmentation.",
            "CUDA Graph recapture completes in ~4s per Tier-2 batch-bucket update.",
        ],
        "falsified_hypotheses": [
            {"round": 29, "hypothesis": "Edit attention kernel outside editable engine surface",
             "reason": "Pre-GPU zero-trust ACL rejected modification in 10ms."},
            {"round": 31, "hypothesis": "3-step speculative verify with eager mask update",
             "reason": "E2E lossless gate failed: mean delta_p=0.0182 > 0.0025 calibrated floor."},
            {"round": 35, "hypothesis": "NVLS symmetric all-reduce threshold patch",
             "reason": "Throughput regressed -0.93% vs frontier; rolled back transactionally."},
        ],
        "open_clues": [
            "Check whether DP prefix-affinity admission can also balance long-prefill queues.",
            "Inspect residual AllReduce share under DP2 topology for overlap opportunities.",
        ],
        "round_journal": [
            {"round": 4, "outcome_class": "CANDIDATE_ADOPTED", "hypothesis": "TP8 -> TP4xDP2", "result": "2021.5 tok/s (+89.00%)"},
            {"round": 31, "outcome_class": "CANDIDATE_REJECTED", "hypothesis": "eager mask update", "result": "Δp=0.0182 fidelity reject"},
            {"round": 34, "outcome_class": "CANDIDATE_ADOPTED", "hypothesis": "prefix-aware DP routing", "result": "5059.3 tok/s (+1.29%)"},
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "TASK_NOTES.md").write_text(
        "# RedRSI-Serve Persistent Task Notes\n\n"
        "## 1. Confirmed Runtime & Code Facts\n"
        "- Prefill attention and MTP speculative verification dominate the 8x H800 critical path.\n"
        "- TP8 -> TP4xDP2 data-parallel attention removed cross-rank KV fragmentation.\n\n"
        "## 2. Falsified Hypotheses\n"
        "- [R31] 3-step speculative verify with eager mask update — fidelity gate Δp=0.0182 > 0.0025.\n\n"
        "## 3. Active Open Clues to Verify\n"
        "- [ ] Check whether DP prefix-affinity admission can also balance long-prefill queues.\n",
        encoding="utf-8",
    )
    (run_dir / "search_protocol.json").write_text(json.dumps({
        "search_started_ts": t0,
        "agent_mode": "parallel",
        "engine_internal_only": False,
        "search_budget_minutes": 120,
        "baseline_commit": "a10f4c2",
        "reference_pack_sha256": "demo-golden-reference-sha256",
        "quality_scope": "fixed-input numerical screening, not end-task qualification",
        "workload": {"metric": "output_tok_s", "requests": 48, "concurrency": 48, "input_tokens": 3840, "output_tokens": 512},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    ensure_baseline_report(run_dir)
    record_investigation_report(
        run_dir, agent_id="agent_coordinator", role="global_coordinator", round_num=12,
        report={
            "status": "propose_candidate", "stop_reason": "completed", "steps_used": 3, "wall_sec": 12.4,
            "decision": {
                "action": "propose_candidate",
                "summary": "DP2xTP4 topology reduces KV fragmentation and unlocks larger chunked prefill windows",
                "inspect_targets": [{"file": "srt/managers/scheduler.py", "symbol": "Scheduler"}],
                "open_clues": ["Check DP prefix-affinity routing for long-prefill skew"],
            },
            "steps_trace": [
                {"step": 1, "action": "tool", "tool": "inspect_runtime_state", "ok": True, "novel_info": True},
                {"step": 2, "action": "tool", "tool": "read_file_range", "ok": True, "novel_info": True},
                {"step": 3, "action": "propose_candidate", "summary": "DP2xTP4 topology plan"},
            ],
        },
    )
    for aid, role, rnd, summary, scope in [
        ("agent_coordinator", "global_coordinator", 12, "Evaluate DP2xTP4 KV headroom & chunked prefill synergy", "launch::dp_size,tp_size"),
        ("agent_kernel_attn", "kernel_attn", 18, "Fuse speculative verify mask into Tier-2 CUDA Graph recapture", "srt/layers/attention/flashinfer_backend.py::verify_mask"),
        ("agent_spec_graph", "spec_graph", 17, "Expand CUDA Graph batch buckets [1..64] for multi-step draft verify", "cuda_graph_runner.py::capture_buckets"),
        ("agent_schedule", "schedule", 12, "Tune chunked prefill token budget to 16384 under prefix-affinity admission", "scheduler::chunked_prefill_16384_token_budget"),
        ("agent_comm_compile", "comm_compile", 10, "Probe NVLS symmetric all-reduce threshold after DP2 rebalance", "custom_all_reduce.py::nvls_threshold"),
    ]:
        record_analysis_plan(
            run_dir, agent_id=aid, role=role, round_num=rnd,
            plan={
                "summary": summary, "target_scope": scope,
                "inspect_targets": [{"file": scope.split("::")[0], "symbol": scope.split("::")[-1] if "::" in scope else ""}],
                "eval_mode": "hot_graph" if role in ("kernel_attn", "spec_graph") else "hot_sched",
            },
        )
    record_stagnation_diagnosis(
        run_dir, agent_id="agent_comm_compile", role="comm_compile", round_num=10, no_gain_streak=4,
        plan={
            "diagnosis": "4 consecutive non-improving all-reduce trials; frontier saturated at 5059 tok/s with DP2 prefix routing.",
            "root_cause_category": "param_saturated",
            "next_round_directive": "Stop retrying symmetric all-reduce thresholds; inspect residual AllReduce overlap inside DP2 attention scheduling instead.",
            "inspect_targets": [{"file": "srt/layers/communicator.py", "symbol": "all_reduce_overlap"}],
            "ban_launch_keys": ["all_reduce_threshold"],
            "force_subtrack": "comm_and_symmmem_fastpath",
        },
    )
    record_round_outcome(
        run_dir, round_num=34, outcome_class="CANDIDATE_ADOPTED",
        hypothesis="[global_coordinator] `scheduler::dp_prefix_affinity_admission`: Enable prefix-aware DP worker routing",
        result_summary="5059.3 tok/s (+1.29%, mode=hot_sched, commit=e94d81b)",
        agent_id="agent_coordinator", role="global_coordinator",
    )
    record_round_outcome(
        run_dir, round_num=35, outcome_class="CANDIDATE_REJECTED",
        hypothesis="[comm_compile] `custom_all_reduce.py::nvls_threshold`: NVLS symmetric all-reduce threshold patch",
        result_summary="Throughput 5012.4 tok/s (-0.93% vs 5059.3 frontier) -> transactional symbol revert",
        agent_id="agent_comm_compile", role="comm_compile",
    )
    compact_analysis = compact_analysis_for_ui(load_analysis_artifacts(run_dir))
    board_payload["analysis"] = compact_analysis
    (run_dir / "shared_board.json").write_text(json.dumps(board_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    latest = runs_root / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir)
    except OSError:
        pass
    return run_dir
