"""ott6-modified: Real-Time Bilingual (EN Default + Instant ZH Toggle) Web Observatory for RedRSI-Serve (`web_dashboard.py`).

Provides a zero-dependency HTTP + JSON + Interactive HTML5 dashboard displaying:
- Live Single-Node & Multi-Cluster Optimization Status
- Adaptive Multi-Agent Workflow Pool Activity (Working vs. SJF Queued vs. GPU Evaluating vs. Idle)
- Real-Time GPU / NPU Hardware Utilization, Verification Task Scheduler Queue, and Three-Tier Eval Latency
- Strictly Monotonic Speedup Step-Curve SVG Chart & Lossless Fidelity Gate Ledger
- Built-in Bilingual Switch (`EN` default, one-click toggle to `中文`) & Technical Report Reference Benchmarks

Usage:
  ./redrsi-serve web --port 8899 [--lang en|zh]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import os
import pathlib
import socketserver
import subprocess
import threading
import time
import urllib.parse
from typing import Any, Dict, List, Optional

# ott6: 新增导入：读取并裁剪运行目录中的分析报告/诊断计划/任务笔记供 Web UI 展示。
from redrsi_serve.analysis_artifacts import compact_analysis_for_ui, load_analysis_artifacts


REPORT_BENCHMARKS: List[Dict[str, Any]] = [
    {"cluster": "16× Ascend 950DT", "model": "Qwen-VL (40K Multimodal Agent)", "engine": "vLLM-Ascend", "regime": "Long-Horizon (From Scratch)", "base": "0.50 QPS", "best": "9.60 QPS", "mult": 19.20, "eval_s": 28.4, "busy_pct": 57.0, "fidelity": "100% Lossless"},
    {"cluster": "8× NVIDIA H800", "model": "Qwen-27B", "engine": "SGLang", "regime": "Online Serving (Controlled)", "base": "1069.6 tok/s", "best": "5059.3 tok/s", "mult": 4.73, "eval_s": 23.9, "busy_pct": 38.8, "fidelity": "Δp = 0.0000"},
    {"cluster": "16× Ascend 910C", "model": "DS-V4.1 (685B)", "engine": "vLLM-Ascend", "regime": "Batch Throughput", "base": "96.3 tok/s", "best": "429.7 tok/s", "mult": 4.46, "eval_s": 31.2, "busy_pct": 45.0, "fidelity": "Δp = 0.0149 (Pass)"},
    {"cluster": "8× GPU-HM", "model": "DS-V4.1 (685B)", "engine": "SGLang", "regime": "Batch Throughput", "base": "1125.9 tok/s", "best": "4605.9 tok/s", "mult": 4.10, "eval_s": 24.5, "busy_pct": 68.4, "fidelity": "Δp = 0.0000"},
    {"cluster": "16× Ascend 910C", "model": "DS-V4.1 (685B)", "engine": "vLLM-Ascend", "regime": "Online Serving (Controlled 5h / 24h)", "base": "85.1 tok/s", "best": "228.8 / 256.3 tok/s", "mult": 2.69, "eval_s": 27.1, "busy_pct": 46.8, "fidelity": "Lossless Pass"},
    {"cluster": "8× GPU-HM", "model": "DS-V4.1 (476-Round)", "engine": "SGLang", "regime": "Long-Horizon Online", "base": "943.0 tok/s", "best": "2294.0 tok/s", "mult": 2.43, "eval_s": 24.1, "busy_pct": 61.5, "fidelity": "Δp = 0.0000"},
    {"cluster": "8× NVIDIA H800", "model": "Qwen-Next", "engine": "SGLang", "regime": "Online Serving (Controlled)", "base": "1436.6 tok/s", "best": "2742.9 tok/s", "mult": 1.91, "eval_s": 21.6, "busy_pct": 96.3, "fidelity": "Δp = 0.0000"},
    {"cluster": "8× NVIDIA H800", "model": "Qwen-Flash (200-Round)", "engine": "SGLang", "regime": "Long-Horizon Multimodal", "base": "1.68 QPS", "best": "2.93 QPS", "mult": 1.74, "eval_s": 25.0, "busy_pct": 54.2, "fidelity": "Δp = 0.0000"},
    {"cluster": "16× Ascend 950DT", "model": "Qwen-VL", "engine": "vLLM-Ascend", "regime": "Batch Throughput", "base": "1612.1 tok/s", "best": "2353.4 tok/s", "mult": 1.46, "eval_s": 28.0, "busy_pct": 62.9, "fidelity": "Δp = 0.0000"},
    {"cluster": "4× NVIDIA H20", "model": "Hy4-Flash", "engine": "SGLang", "regime": "Online Serving (Controlled)", "base": "717.8 tok/s", "best": "949.2 tok/s", "mult": 1.32, "eval_s": 27.4, "busy_pct": 31.5, "fidelity": "Δp = 0.0000"},
    {"cluster": "8× NVIDIA H800", "model": "Qwen-27B", "engine": "vLLM", "regime": "Online Serving (Controlled)", "base": "991.1 tok/s", "best": "1294.7 tok/s", "mult": 1.31, "eval_s": 26.2, "busy_pct": 17.1, "fidelity": "Δp = 0.0000"},
    {"cluster": "8× NVIDIA H20", "model": "DS-V4.1 (685B)", "engine": "SGLang", "regime": "Online Serving (Controlled)", "base": "709.5 tok/s", "best": "898.6 tok/s", "mult": 1.27, "eval_s": 29.4, "busy_pct": 70.3, "fidelity": "Δp = 0.0000"},
]


def load_remote_clusters(clusters_json: Optional[pathlib.Path] = None) -> List[Dict[str, Any]]:
    candidates: List[pathlib.Path] = []
    if clusters_json:
        candidates.append(clusters_json)
    env_p = (os.environ.get("REDRSI_CLUSTERS_JSON") or os.environ.get("ORSI_CLUSTERS_JSON") or "").strip()
    if env_p:
        candidates.append(pathlib.Path(env_p).expanduser())
    candidates.extend([
        pathlib.Path.cwd() / ".redrsi.clusters.json",
        pathlib.Path(__file__).resolve().parents[1] / ".redrsi.clusters.json",
    ])
    for p in candidates:
        if p.is_file():
            try:
                items = json.loads(p.read_text(encoding="utf-8"))
                out: List[Dict[str, Any]] = []
                for it in items:
                    if isinstance(it, dict) and it.get("id"):
                        d = dict(it)
                        if d.get("key"):
                            d["key"] = os.path.expanduser(str(d["key"]))
                        out.append(d)
                if out:
                    return out
            except Exception:
                pass
    return []


REMOTE_PROBE_SNIPPET = r"""python3 -c '
import glob, json, os, subprocess, sys, time

rdir = sys.argv[1]
if not os.path.isdir(rdir):
    cands = sorted(glob.glob("./runs/*"), key=os.path.getmtime, reverse=True)
    rdir = cands[0] if cands else rdir

out = {"run_dir": rdir, "fetched_ts": time.time(), "board": None, "evolution": None, "hw": {}, "log_tail": [], "analysis_artifacts": {}}
bp = os.path.join(rdir, "shared_board.json")
if os.path.isfile(bp):
    try:
        out["board"] = json.load(open(bp, encoding="utf-8"))
    except Exception as e:
        out["board_err"] = str(e)

ep = os.path.join(rdir, "workflow_evolution_state.json")
if os.path.isfile(ep):
    try:
        out["evolution"] = json.load(open(ep, encoding="utf-8"))
    except Exception:
        pass

# ott6: 远程读取分析报告/诊断计划/任务笔记与旧版轮次目录产物
arts = {}
for _k, _fn in (
    ("analysis_report", "analysis_report.json"),
    ("analysis_plan", "analysis_plan.json"),
    ("task_notes", "task_notes.json"),
    ("search_protocol", "search_protocol.json"),
):
    _fp = os.path.join(rdir, _fn)
    if os.path.isfile(_fp):
        try:
            arts[_k] = json.load(open(_fp, encoding="utf-8"))
        except Exception:
            pass
legacy_plans = []
legacy_diag = []
_nw = os.path.join(rdir, "nested_workflows")
if os.path.isdir(_nw):
    try:
        for _ad in sorted(os.listdir(_nw)):
            _adp = os.path.join(_nw, _ad)
            if not os.path.isdir(_adp):
                continue
            _role = _ad[6:] if _ad.startswith("agent_") else _ad
            for _rn in sorted(os.listdir(_adp))[-40:]:
                _rrp = os.path.join(_adp, _rn)
                if not os.path.isdir(_rrp):
                    continue
                try:
                    _rnum = int(_rn.split("_")[-1])
                except Exception:
                    _rnum = 0
                _ap = os.path.join(_rrp, "analyze_output.json")
                if os.path.isfile(_ap):
                    try:
                        _d = json.load(open(_ap, encoding="utf-8"))
                        if isinstance(_d, dict):
                            _sum = str(_d.get("summary") or _d.get("hypothesis") or _d.get("mechanism") or "")[:600]
                            _sc = str(_d.get("target_scope") or "")[:220]
                            if _sum or _sc:
                                legacy_plans.append({
                                    "ts": os.path.getmtime(_ap), "source": "analyze", "agent_id": _ad,
                                    "role": _role, "round": _rnum, "summary": _sum, "target_scope": _sc,
                                    "inspect_targets": _d.get("inspect_targets") if isinstance(_d.get("inspect_targets"), list) else [],
                                    "fleet_actions": _d.get("fleet_actions") if isinstance(_d.get("fleet_actions"), list) else [],
                                    "eval_mode": _d.get("eval_mode") or "", "execution_path": _d.get("execution_path") or _d.get("mode") or "",
                                })
                    except Exception:
                        pass
                _ip = os.path.join(_rrp, "investigate", "investigation_report.json")
                if os.path.isfile(_ip):
                    try:
                        _d = json.load(open(_ip, encoding="utf-8"))
                        _dec = _d.get("decision") if isinstance(_d.get("decision"), dict) else {}
                        _sum = str(_dec.get("summary") or _dec.get("reason") or _dec.get("hypothesis") or "")[:600]
                        if _sum:
                            legacy_diag.append({
                                "ts": os.path.getmtime(_ip), "source": "investigation", "kind": "investigation_report",
                                "agent_id": _ad, "role": _role, "round": _rnum,
                                "status": str(_d.get("status") or _dec.get("action") or "")[:80],
                                "stop_reason": _d.get("stop_reason") or "", "steps_used": _d.get("steps_used"),
                                "diagnosis": _sum, "next_round_directive": _sum,
                                "inspect_targets": _dec.get("inspect_targets") if isinstance(_dec.get("inspect_targets"), list) else [],
                                "open_clues": _dec.get("open_clues") if isinstance(_dec.get("open_clues"), list) else [],
                                "evidence": {"action": _dec.get("action") or _d.get("status") or "", "stop_reason": _d.get("stop_reason") or "", "steps_used": _d.get("steps_used")},
                            })
                    except Exception:
                        pass
    except Exception:
        pass
arts["legacy_plans"] = legacy_plans[-120:]
arts["legacy_diagnoses"] = legacy_diag[-120:]
_br = os.path.join(rdir, "bootstrap", "result.json")
if os.path.isfile(_br):
    try:
        arts["bootstrap_result"] = json.load(open(_br, encoding="utf-8"))
    except Exception:
        pass
out["analysis_artifacts"] = arts

dl = os.path.join(rdir, "daemon.log")
if os.path.isfile(dl):
    try:
        with open(dl, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - 3500))
            out["log_tail"] = [ln.strip() for ln in f.read().decode("utf-8", "ignore").splitlines() if ln.strip()][-8:]
    except Exception:
        pass

try:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=2.5
    )
    if r.returncode == 0 and r.stdout.strip():
        gpus = []
        for ln in r.stdout.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                gpus.append({"id": int(parts[0]), "util": float(parts[1]), "mem_used_mb": float(parts[2]), "mem_total_mb": float(parts[3])})
        if gpus:
            out["hw"] = {
                "vendor": "nvidia",
                "count": len(gpus),
                "avg_util_pct": round(sum(g["util"] for g in gpus) / len(gpus), 1),
                "max_util_pct": round(max(g["util"] for g in gpus), 1),
                "mem_used_gb": round(sum(g["mem_used_mb"] for g in gpus) / 1024.0, 1),
                "mem_total_gb": round(sum(g["mem_total_mb"] for g in gpus) / 1024.0, 1),
                "devices": gpus,
            }
except Exception:
    pass

print(json.dumps(out, ensure_ascii=False))
'"""


def _clean_ssh_env() -> Dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        env.pop(k, None)
    return env


def _merge_unique_env(seq: List[Dict[str, Any]], keys: tuple) -> List[Dict[str, Any]]:
    # ott6: 合并 legacy 扫描结果并按关键字段去重，避免分析报告/计划重复展示。
    out: List[Dict[str, Any]] = []
    seen = set()
    for item in seq:
        if not isinstance(item, dict):
            continue
        sig = tuple(str(item.get(k, ""))[:240] for k in keys)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(item)
    return out


def _normalize_analysis_payload(raw: Dict[str, Any], board: Dict[str, Any]) -> Dict[str, Any]:
    # ott6: 将远程/本地与旧版目录产物统一裁剪为 Web Observatory 展示所需的分析报告/诊断计划载荷。
    arts = raw.get("analysis_artifacts") if isinstance(raw.get("analysis_artifacts"), dict) else {}
    if "diagnoses" in arts and "plans" in arts and "analysis_report" not in arts and "analysis_plan" not in arts:
        # Local collector already produced the compact UI payload via load_analysis_artifacts.
        compact = dict(arts)
        compact.setdefault("baseline", {})
        compact.setdefault("task_notes", {})
        return compact

    report = dict(arts.get("analysis_report") or {}) if isinstance(arts.get("analysis_report"), dict) else {}
    plan = dict(arts.get("analysis_plan") or {}) if isinstance(arts.get("analysis_plan"), dict) else {}
    report["diagnoses"] = _merge_unique_env(
        list(report.get("diagnoses") or []) + list(arts.get("legacy_diagnoses") or []),
        ("source", "kind", "agent_id", "round", "diagnosis"),
    )
    plan["plans"] = _merge_unique_env(
        list(plan.get("plans") or []) + list(arts.get("legacy_plans") or []),
        ("source", "agent_id", "round", "summary", "target_scope"),
    )
    # Legacy stagnation doctor local files (if run-level artifacts predate this feature)
    nw_dir = pathlib.Path(str(raw.get("run_dir") or "")) / "nested_workflows"
    if nw_dir.is_dir():
        legacy_doc: List[Dict[str, Any]] = []
        for d_fp in sorted(nw_dir.glob("*/*/stagnation_doctor/diagnosis_plan.json"))[-30:]:
            try:
                dp = json.loads(d_fp.read_text(encoding="utf-8"))
                if isinstance(dp, dict):
                    helper = d_fp.parents[2].name
                    role = helper[6:] if helper.startswith("agent_") else helper
                    legacy_doc.append({
                        "ts": d_fp.stat().st_mtime,
                        "agent_id": helper,
                        "role": role,
                        "round": dp.get("round"),
                        "diagnosis": dp.get("diagnosis", ""),
                        "root_cause_category": dp.get("root_cause_category", ""),
                        "next_round_directive": dp.get("next_round_directive", ""),
                        "inspect_targets": dp.get("inspect_targets") or [],
                        "ban_launch_keys": dp.get("ban_launch_keys") or [],
                        "force_subtrack": dp.get("force_subtrack", ""),
                        "recalibrate_accepted_baseline": bool(dp.get("recalibrate_accepted_baseline")),
                    })
            except Exception:
                continue
        plan["doctor_directives"] = _merge_unique_env(
            list(plan.get("doctor_directives") or []) + legacy_doc,
            ("agent_id", "round", "diagnosis"),
        )

    artifacts = {
        "report": report,
        "plan": plan,
        "task_notes": arts.get("task_notes") if isinstance(arts.get("task_notes"), dict) else report.get("task_notes") or {},
        "search_protocol": arts.get("search_protocol") if isinstance(arts.get("search_protocol"), dict) else plan.get("search_protocol") or {},
        "bootstrap": arts.get("bootstrap_result") if isinstance(arts.get("bootstrap_result"), dict) else (
            raw.get("bootstrap") if isinstance(raw.get("bootstrap"), dict) else {}
        ),
        "files": {},
    }
    compact = compact_analysis_for_ui(artifacts)

    # Fallback: board-embedded compact analysis (demo) or synthesize baseline diagnosis from board.
    if not compact.get("diagnoses") and not compact.get("plans"):
        embedded = board.get("analysis") if isinstance(board.get("analysis"), dict) else None
        if embedded:
            return embedded
    if not compact.get("baseline") or not compact.get("model_name"):
        base = compact.get("baseline") if isinstance(compact.get("baseline"), dict) else {}
        profiler = board.get("profiler_report") if isinstance(board.get("profiler_report"), dict) else {}
        wf = board.get("stage_waterfall") or profiler.get("stage_waterfall") or {}
        compact["model_name"] = compact.get("model_name") or str(board.get("model_name") or "")
        compact["topology_summary"] = compact.get("topology_summary") or str(board.get("topology_summary") or "")
        compact["status"] = compact.get("status") or str(board.get("status") or "")
        compact["baseline"] = {
            **base,
            "baseline_tok_s": base.get("baseline_tok_s") or float(board.get("baseline_tok_s") or 0.0),
            "baseline_ms": base.get("baseline_ms") or float(board.get("baseline_ms") or 0.0),
            "current_best_tok_s": base.get("current_best_tok_s") or float(board.get("current_best_tok_s") or 0.0),
            "roofline": base.get("roofline") or board.get("roofline") or {},
            "stage_waterfall": base.get("stage_waterfall") or wf,
            "primary_bottleneck_stage": base.get("primary_bottleneck_stage") or (wf or {}).get("primary_bottleneck_stage") or "",
            "accelerator_profile": base.get("accelerator_profile") or {
                k: (board.get("accelerator_profile") or {}).get(k)
                for k in ("vendor", "count", "name", "mem_gb", "arch")
                if (board.get("accelerator_profile") or {}).get(k) is not None
            },
            "current_launch": base.get("current_launch") or board.get("current_launch") or {},
            "workload": base.get("workload") or profiler.get("full_workload_observation") or {},
        }
        if not compact.get("hotspots"):
            compact["hotspots"] = [
                {"kernel": str(h.get("kernel") or ""), "share_pct": h.get("share_pct"), "self_ms": h.get("self_ms")}
                for h in (board.get("hotspots") or [])[:8] if isinstance(h, dict)
            ]
        if not compact.get("objective"):
            compact["objective"] = {
                "goal": "Maximize verified lossless end-to-end serving throughput",
                "baseline_tok_s": compact["baseline"].get("baseline_tok_s"),
                "current_best_tok_s": compact["baseline"].get("current_best_tok_s"),
                "sol_max_output_tok_s": (compact["baseline"].get("roofline") or {}).get("sol_max_output_tok_s"),
                "primary_bottleneck_stage": compact["baseline"].get("primary_bottleneck_stage"),
                "model_name": compact.get("model_name"),
            }
    compact.setdefault("task_notes", {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []})
    compact.setdefault("diagnoses", [])
    compact.setdefault("plans", [])
    compact.setdefault("doctor_directives", [])
    compact.setdefault("latest_by_agent", {})
    compact.setdefault("next_targets", [])
    compact.setdefault("search_protocol", {})
    compact.setdefault("objective", {})
    compact.setdefault("hotspots", [])
    return compact


def _normalize_cluster_payload(meta: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    b = raw.get("board") or {}
    ev = raw.get("evolution") or b.get("workflow_evolution") or {}
    hw = raw.get("hw") or {}

    base = float(b.get("baseline_tok_s") or b.get("baseline_throughput_tok_s") or 0.0)
    best = float(b.get("current_best_tok_s") or b.get("best_tok_s") or b.get("best_throughput_tok_s") or 0.0)
    speedup_mult = round(best / base, 3) if (base > 0 and best > 0) else (1.0 if base > 0 else 0.0)
    gain_pct = round((best / base - 1.0) * 100.0, 2) if (base > 0 and best > 0) else 0.0

    roof = b.get("roofline") or {}
    sol_tps = float(roof.get("sol_max_output_tok_s") or roof.get("theoretical_sol_tok_s") or roof.get("sol_tok_s") or 0.0)
    sol_pct = float(b.get("sol_ratio_pct") or 0.0)
    if sol_pct <= 0 and sol_tps > 0 and best > 0:
        sol_pct = round(min(100.0, (best / sol_tps) * 100.0), 1)

    sched = b.get("scheduler_telemetry") or b.get("gpu_scheduler") or {}
    gpu_lock = b.get("gpu_lock") or {}
    fetched_ts = float(raw.get("fetched_ts") or time.time())
    wall_sec = float(b.get("wall_sec") or 0.0)
    started_ts = float(b.get("started_ts") or b.get("created_ts") or (fetched_ts - wall_sec if wall_sec > 0 else 0.0))

    acc_list = b.get("accepted_ledger") or b.get("accepted_commits") or []
    rej_list = b.get("rejected_recent") or []

    if not hw:
        bhw = b.get("hardware_utilization") or {}
        bdevs = bhw.get("latest_devices") or []
        aprofile = b.get("accelerator_profile") or {}
        if bdevs:
            utils = [float(d.get("util_pct") or d.get("aicore_pct") or d.get("sm_util_pct") or d.get("util") or 0.0) for d in bdevs]
            mem_u = sum(float(d.get("mem_used_mb") or 0.0) for d in bdevs)
            mem_t = sum(float(d.get("mem_total_mb") or 0.0) for d in bdevs)
            hw = {
                "vendor": aprofile.get("vendor", "gpu"),
                "count": len(bdevs),
                "avg_util_pct": round(float(bhw.get("mean_sampled_gpu_busy_pct") if bhw.get("mean_sampled_gpu_busy_pct") is not None else (sum(utils) / len(utils))), 1),
                "max_util_pct": round(max(utils), 1) if utils else 0.0,
                "mem_used_gb": round(mem_u / 1024.0, 1) if mem_u > 0 else 0.0,
                "mem_total_gb": round(mem_t / 1024.0, 1) if mem_t > 0 else round(float(aprofile.get("mem_gb") or 0.0) * len(bdevs), 1),
                "devices": [
                    {
                        "id": int(d.get("index", d.get("id", i))),
                        "util": float(d.get("util_pct") or d.get("aicore_pct") or d.get("sm_util_pct") or d.get("util") or 0.0),
                        "mem_used_mb": float(d.get("mem_used_mb") or 0.0),
                        "mem_total_mb": float(d.get("mem_total_mb") or 0.0),
                    }
                    for i, d in enumerate(bdevs)
                ],
            }
        else:
            fallback_cnt = int(aprofile.get("count") or b.get("tp_size") or 0)
            if fallback_cnt > 0:
                hw = {
                    "vendor": aprofile.get("vendor", "gpu"),
                    "count": fallback_cnt,
                    "avg_util_pct": 0.0,
                    "max_util_pct": 0.0,
                    "mem_used_gb": 0.0,
                    "mem_total_gb": round(float(aprofile.get("mem_gb") or 0.0) * fallback_cnt, 1),
                    "devices": [],
                }

    sched_busy_pct = float(gpu_lock.get("gpu_busy_ratio_pct") or 0.0)
    eval_busy_s = float(gpu_lock.get("gpu_busy_total_s") or b.get("total_gpu_eval_sec") or 0.0)
    if eval_busy_s <= 0 and (acc_list or rej_list):
        eval_busy_s = sum(float(x.get("gpu_eval_sec") or 0.0) for x in acc_list) + sum(float(x.get("gpu_eval_sec") or 0.0) for x in rej_list)
    no_ready_s = float(sched.get("no_ready_total_sec") or gpu_lock.get("no_ready_total_s") or 0.0)
    if sched_busy_pct <= 0 and wall_sec > 5.0 and eval_busy_s > 0:
        sched_busy_pct = round(min(100.0, (eval_busy_s / wall_sec) * 100.0), 1)

    agents_raw = b.get("agents") if b.get("agents") is not None else (b.get("agent_live") or [])
    agent_items: List[Dict[str, Any]] = []
    if isinstance(agents_raw, dict):
        for aid, info in sorted(agents_raw.items()):
            if isinstance(info, dict):
                d = dict(info)
                d.setdefault("agent_id", aid)
                agent_items.append(d)
    elif isinstance(agents_raw, list):
        agent_items = [x for x in agents_raw if isinstance(x, dict)]

    agents_out: List[Dict[str, Any]] = []
    working_cnt = 0
    eval_cnt = 0
    board_status = str(b.get("status") or "")
    lock_holder = str(gpu_lock.get("holder") or "") if gpu_lock.get("locked") else ""
    for info in sorted(agent_items, key=lambda x: str(x.get("agent_id") or "")):
        aid = str(info.get("agent_id") or info.get("role") or "agent")
        if aid == "agent_bootstrap" and board_status not in ("initializing", "bootstrapping", ""):
            continue
        st = str(info.get("state") or info.get("stage") or info.get("status") or "idle")
        st_low = st.lower()
        if st_low in ("stopped", "removed", "pruned", "bootstrap_complete"):
            continue
        is_holder = bool(lock_holder) and lock_holder == aid
        if is_holder or (not lock_holder and st_low in ("testing_on_gpu", "testing_operator_probe") and eval_cnt == 0):
            state_cat = "gpu_eval"
            eval_cnt += 1
            working_cnt += 1
        elif "queued" in st_low or "5/6" in st_low:
            state_cat = "queued"
            working_cnt += 1
        elif any(x in st_low for x in ("idle", "sleep", "done")) and not is_holder:
            state_cat = "idle"
        else:
            state_cat = "working"
            working_cnt += 1
        acc_i = int(info.get("accepts") or 0)
        sub_i = int(info.get("submissions") or info.get("gpu_evals") or 0)
        rej_i = int(info.get("rejects") if info.get("rejects") is not None else max(0, sub_i - acc_i))
        agents_out.append({
            "agent_id": aid,
            "role": str(info.get("role") or aid.replace("agent_", "")),
            "state": state_cat,
            "stage": st,
            "detail": str(info.get("detail") or info.get("target") or info.get("target_scope") or "")[:95],
            "accepts": acc_i,
            "rejects": rej_i,
            "prompt_tokens": int(info.get("prompt_tokens") or 0),
            "completion_tokens": int(info.get("completion_tokens") or 0),
            "llm_tok_s": float(info.get("llm_tok_s") or 0.0),
        })

    traj = [{"t_min": 0.0, "tok_s": round(base, 2), "label": "Baseline (1.00x)"}] if base > 0 else []
    best_so_far = base
    for a in acc_list:
        tps = float(a.get("after_tok_s") or 0.0)
        fts = float(a.get("finished_ts") or 0.0)
        rel_m = round(max(0.1, (fts - started_ts) / 60.0), 2) if (fts > 0 and started_ts > 0) else round(len(traj) * 3.0, 1)
        if tps >= best_so_far and tps > 0:
            best_so_far = tps
            traj.append({
                "t_min": rel_m,
                "tok_s": round(tps, 2),
                "label": f"#{a.get('seq_id')} {a.get('role')} (+{a.get('speedup_pct')}%)",
            })

    hot_evals = [
        float(x.get("gpu_eval_sec") or 0.0)
        for x in (list(acc_list) + list(rej_list))
        if str(x.get("apply_mode") or "") in ("hot_fast", "hot_graph", "hot_sched", "hot_code", "hot_cuda_cpp", "probe_reject", "golden_reject")
        and float(x.get("gpu_eval_sec") or 0.0) > 0
    ]
    hot_evals.sort()
    median_hot_s = round(hot_evals[len(hot_evals) // 2], 2) if hot_evals else None

    # ott6: 归一化分析报告/诊断计划，并附加到每个智能体的最新计划字段。
    analysis_payload = _normalize_analysis_payload(raw, b)
    latest_by_agent = analysis_payload.get("latest_by_agent") if isinstance(analysis_payload.get("latest_by_agent"), dict) else {}
    for ag in agents_out:
        lp = latest_by_agent.get(ag.get("agent_id"))
        if isinstance(lp, dict) and (lp.get("summary") or lp.get("diagnosis")):
            ag["latest_plan"] = {
                "round": lp.get("round"),
                "source": lp.get("source", ""),
                "summary": str(lp.get("summary") or lp.get("diagnosis") or "")[:220],
                "target_scope": str(lp.get("target_scope") or "")[:160],
                "inspect_targets": lp.get("inspect_targets") or [],
            }

    return {
        "id": meta.get("id", ""),
        "label": meta.get("label", meta.get("id", "")),
        "card": b.get("topology_summary") or meta.get("card", ""),
        "engine": meta.get("engine", "RSI-Adapted Engine"),
        "model": b.get("model_name") or meta.get("model", ""),
        "host": meta.get("ip", "local"),
        "run_dir": raw.get("run_dir") or meta.get("run_dir", ""),
        "status": str(b.get("status") or ("booting" if raw.get("log_tail") else "offline")),
        "stop_reason": str(b.get("stop_reason") or "")[:180],
        "wall_sec": wall_sec,
        "baseline_tok_s": round(base, 2),
        "best_tok_s": round(best, 2),
        "speedup_mult": speedup_mult,
        "gain_pct": gain_pct,
        "sol_tok_s": round(sol_tps, 1),
        "sol_pct": sol_pct,
        "accepted_count": len(acc_list),
        "rejected_count": len(rej_list),
        "median_hot_eval_s": median_hot_s,
        "sched_busy_pct": sched_busy_pct,
        "no_ready_sec": round(no_ready_s, 1),
        "ready_q_depth": int(gpu_lock.get("ready_queue_depth") if gpu_lock.get("ready_queue_depth") is not None else len(sched.get("ready") or [])),
        "gpu_lock": {
            "locked": bool(gpu_lock.get("locked")),
            "holder": str(gpu_lock.get("holder") or ""),
            "stage": str(gpu_lock.get("stage") or "idle"),
            "target_scope": str(gpu_lock.get("target_scope") or "")[:80],
        },
        "hw": hw,
        "agents": agents_out,
        "working_agents": working_cnt,
        "eval_agents": eval_cnt,
        "total_agents": len(agents_out),
        "workflow_evolution": {
            "generation": int(ev.get("generation") or 1),
            "mode": str(ev.get("default_mode") or "adaptive"),
            "dead_symbols_count": len(ev.get("dead_symbols") or []),
            "fleet_events": (b.get("fleet_events") or ev.get("fleet_events") or [])[-6:],
        },
        "trajectory": traj,
        "accepted_commits": [
            {
                "seq_id": a.get("seq_id"),
                "role": a.get("role"),
                "mode": a.get("apply_mode"),
                "after_tok_s": a.get("after_tok_s"),
                "speedup_pct": a.get("speedup_pct"),
                "gpu_eval_sec": a.get("gpu_eval_sec"),
                "scope": str(a.get("target_scope") or "")[:90],
            }
            for a in acc_list[-10:]
        ],
        "recent_rejects": [
            {
                "seq_id": r.get("seq_id"),
                "role": r.get("role"),
                "gpu_eval_sec": r.get("gpu_eval_sec"),
                "reason": str(r.get("reject_reason") or "")[:130],
            }
            for r in rej_list[-6:]
        ],
        "llm_telemetry": (b.get("deepseek_telemetry") or b.get("llm_server_live") or {}),
        "analysis": analysis_payload,
        "started_ts": started_ts,
        "log_tail": raw.get("log_tail") or [],
        "updated_ts": time.time(),
    }


class ObservatoryStateCollector:
    """Polls local `./runs` directory and optional SSH clusters configured in `.redrsi.clusters.json`."""

    def __init__(
        self,
        *,
        local_runs_root: Optional[pathlib.Path] = None,
        clusters_json: Optional[pathlib.Path] = None,
        poll_interval: float = 3.0,
    ) -> None:
        default_local = pathlib.Path.cwd() / "runs"
        if not default_local.is_dir():
            default_local = pathlib.Path(__file__).resolve().parents[1] / "runs"
        self.local_runs_root = local_runs_root or default_local
        self.remote_clusters = load_remote_clusters(clusters_json)
        self.poll_interval = poll_interval
        self._lock = threading.Lock()
        self._clusters: Dict[str, Dict[str, Any]] = {}
        self._last_poll_ts: float = 0.0
        self._poll_count: int = 0
        self._stop = threading.Event()
        self._poll_once()

    def start(self) -> None:
        t = threading.Thread(target=self._loop, name="redrsi-web-poller", daemon=True)
        t.start()

    def _probe_one_remote(self, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cmd = ["ssh", "-p", str(meta.get("port", 22))]
        if meta.get("key"):
            cmd.extend(["-i", str(meta["key"])])
        if meta.get("ssh_jump"):
            cmd.extend(["-J", str(meta["ssh_jump"])])
        cmd.extend([
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            f"{meta.get('user', 'root')}@{meta['ip']}",
            f"{REMOTE_PROBE_SNIPPET} {meta.get('run_dir', './runs')}",
        ])
        try:
            r = subprocess.run(cmd, env=_clean_ssh_env(), capture_output=True, text=True, timeout=12)
            if r.returncode == 0 and r.stdout.strip():
                lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip().startswith("{")]
                if lines:
                    return _normalize_cluster_payload(meta, json.loads(lines[-1]))
        except Exception:
            pass
        return None

    def _poll_once(self) -> None:
        if self.local_runs_root and self.local_runs_root.is_dir():
            seen = []
            for p in sorted(self.local_runs_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_symlink():
                    continue
                bp = p / "shared_board.json"
                if bp.is_file():
                    seen.append(p)
                    if len(seen) >= 8:
                        break
            for p in seen:
                try:
                    b = json.loads((p / "shared_board.json").read_text(encoding="utf-8"))
                    log_tail: List[str] = []
                    dl = p / "daemon.log"
                    if dl.is_file():
                        log_tail = [x.strip() for x in dl.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()][-8:]
                    meta = {
                        "id": p.name,
                        "label": p.name,
                        "card": b.get("topology_summary") or b.get("gpu_name", "Local Accelerator"),
                        "engine": "RSI-Adapted Engine",
                        "model": b.get("model_name", ""),
                        "ip": "local",
                        "run_dir": str(p),
                    }
                    # ott6: 本地采集同时读取 analysis_report/analysis_plan/task_notes 并裁剪给 UI。
                    try:
                        analysis_compact = compact_analysis_for_ui(load_analysis_artifacts(p))
                    except Exception:
                        analysis_compact = {}
                    norm = _normalize_cluster_payload(meta, {
                        "run_dir": str(p), "board": b, "log_tail": log_tail,
                        "analysis_artifacts": analysis_compact,
                    })
                    with self._lock:
                        self._clusters[p.name] = norm
                except Exception:
                    pass

        if self.remote_clusters:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(self.remote_clusters))) as pool:
                for fut in concurrent.futures.as_completed([pool.submit(self._probe_one_remote, m) for m in self.remote_clusters]):
                    res = fut.result()
                    if res is not None:
                        with self._lock:
                            self._clusters[res["id"]] = res

        with self._lock:
            self._last_poll_ts = time.time()
            self._poll_count += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception:
                pass
            self._stop.wait(self.poll_interval)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            clusters = list(self._clusters.values())
            last_ts = self._last_poll_ts
            cnt = self._poll_count

        def _cluster_sort_key(c: Dict[str, Any]) -> tuple[int, float]:
            st = str(c.get("status") or "").lower()
            rank = 0 if st in ("running", "initializing", "booting") else (1 if st in ("stopped_roofline", "stopped_converged", "stopped_manual") else 2)
            return (rank, -float(c.get("started_ts") or c.get("updated_ts") or 0.0))

        clusters.sort(key=_cluster_sort_key)
        active_clusters = sum(1 for c in clusters if c["status"] in ("running", "initializing", "booting"))
        total_working = sum(c["working_agents"] for c in clusters)
        total_agents = sum(c["total_agents"] for c in clusters)
        total_devs = sum(int((c.get("hw") or {}).get("count") or 0) for c in clusters)
        live_mults = [c["speedup_mult"] for c in clusters if c["speedup_mult"] > 0]
        peak_live_mult = max(live_mults) if live_mults else 1.0
        peak_report_mult = max(x["mult"] for x in REPORT_BENCHMARKS)

        hw_utils = [float((c.get("hw") or {}).get("avg_util_pct") or 0.0) for c in clusters if c.get("hw")]
        avg_hw_util = round(sum(hw_utils) / len(hw_utils), 1) if hw_utils else 0.0
        sched_utils = [float(c.get("sched_busy_pct") or 0.0) for c in clusters if float(c.get("sched_busy_pct") or 0.0) > 0]
        avg_sched_util = round(sum(sched_utils) / len(sched_utils), 1) if sched_utils else 0.0
        llm_live = next((c["llm_telemetry"] for c in clusters if (c.get("llm_telemetry") or {}).get("model")), None)
        if not llm_live:
            llm_live = next((c["llm_telemetry"] for c in clusters if c.get("llm_telemetry")), {})
        if not llm_live.get("model"):
            env_model = os.environ.get("REDRSI_LLM_MODEL") or os.environ.get("OPENAI_MODEL") or ""
            env_base = os.environ.get("REDRSI_LLM_API_BASE") or os.environ.get("OPENAI_BASE_URL") or ""
            if env_model or env_base:
                llm_live = {**llm_live, "model": env_model, "api_base": env_base}

        return {
            "server_ts": time.time(),
            "last_poll_ts": last_ts,
            "poll_count": cnt,
            "summary": {
                "active_clusters": active_clusters,
                "total_clusters": len(clusters),
                "total_accelerators": total_devs,
                "working_agents": total_working,
                "total_agents": total_agents,
                "peak_live_mult": peak_live_mult,
                "peak_report_mult": peak_report_mult,
                "avg_hw_util_pct": avg_hw_util,
                "avg_sched_util_pct": avg_sched_util,
                "llm_backend": llm_live,
            },
            "clusters": clusters,
            "report_benchmarks": REPORT_BENCHMARKS,
        }


def build_index_html(default_lang: str = "en") -> str:
    init_lang = "zh" if str(default_lang).lower().startswith("zh") else "en"
    return INDEX_HTML_TEMPLATE.replace("__DEFAULT_LANG__", init_lang)


_OBSERVATORY_HTML_PATH = pathlib.Path(__file__).resolve().parent / "data" / "observatory.html"
INDEX_HTML_TEMPLATE = _OBSERVATORY_HTML_PATH.read_text(encoding="utf-8")


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_observatory(
    host: str = "127.0.0.1",
    port: int = 8899,
    local_runs_root: Optional[pathlib.Path] = None,
    clusters_json: Optional[pathlib.Path] = None,
    default_lang: str = "en",
) -> None:
    collector = ObservatoryStateCollector(local_runs_root=local_runs_root, clusters_json=clusters_json)
    collector.start()
    index_bytes = build_index_html(default_lang=default_lang).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/api/status", "/api/state"):
                body = json.dumps(collector.snapshot(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path.startswith("/api/"):
                err_body = json.dumps(
                    {"error": f"Unknown API endpoint: {parsed.path}", "available_endpoints": ["/api/status", "/api/state"]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(index_bytes)))
            self.end_headers()
            self.wfile.write(index_bytes)

    srv = _ThreadingHTTPServer((host, port), Handler)
    print(f"[RedRSI-Serve Observatory] Live Web UI listening at http://{host}:{port} (default lang={default_lang}, EN/中文 switchable)", flush=True)
    srv.serve_forever()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RedRSI-Serve Real-Time Bilingual Web Observatory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--lang", default="en", choices=["en", "zh"], help="Default UI language ('en' or 'zh')")
    ap.add_argument("--local-runs-root", default="")
    ap.add_argument("--clusters-json", default="")
    args = ap.parse_args(argv)
    serve_observatory(
        host=args.host,
        port=args.port,
        local_runs_root=pathlib.Path(args.local_runs_root).resolve() if args.local_runs_root else None,
        clusters_json=pathlib.Path(args.clusters_json).resolve() if args.clusters_json else None,
        default_lang=args.lang,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
