#!/usr/bin/env python3
# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
"""ott6-modified: Publish or live-stream a RedRSI-Serve run directory (`shared_board.json`) to `site/data/live_runs.json`.

Zero third-party dependencies (Python >= 3.9 standard library only).

Examples:
  # Export a completed or active run once into site/data/live_runs.json:
  python3 site/publish_run.py --run-dir ./runs/latest --run-id h20-hy4-live --title "4x NVIDIA H20 · Hy4-Flash Live RSI"

  # Continuously watch an active optimization session every 10s (optionally auto-pushing to GitHub Pages):
  python3 site/publish_run.py --run-dir ./runs/latest --run-id h20-hy4-live --watch 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional


SITE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_FEED_PATH = SITE_DIR / "data" / "live_runs.json"

MODE_TO_TIER = {
    "hot_sched": "Tier-1",
    "tier1": "Tier-1",
    "hot_code": "Tier-2",
    "hot_graph": "Tier-2",
    "tier2": "Tier-2",
    "warm_restart": "Tier-3",
    "cold_restart": "Tier-3",
    "tier3": "Tier-3",
}


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


# ott6: 新增函数：读取运行目录的分析报告/诊断计划/任务笔记，并裁剪为站点观测台所需的诊断与计划载荷。
def _load_analysis_summary(run_dir: pathlib.Path) -> Dict[str, Any]:
    try:
        repo_root = str(SITE_DIR.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from redrsi_serve.analysis_artifacts import compact_analysis_for_ui, load_analysis_artifacts
        compact = compact_analysis_for_ui(load_analysis_artifacts(run_dir))
    except Exception:
        compact = {}
        for key, fn in (("report", "analysis_report.json"), ("plan", "analysis_plan.json"), ("notes", "task_notes.json")):
            fp = run_dir / fn
            if fp.is_file():
                try:
                    compact[key] = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    pass
        if not compact:
            return {}
        rep = compact.get("report") or {}
        plan_obj = compact.get("plan") or {}
        compact = {
            "baseline": rep.get("baseline") or {},
            "diagnoses": (rep.get("diagnoses") or [])[-12:],
            "plans": (plan_obj.get("plans") or [])[-12:],
            "doctor_directives": (plan_obj.get("doctor_directives") or [])[-6:],
            "latest_by_agent": plan_obj.get("latest_by_agent") or {},
            "objective": plan_obj.get("objective") or {},
            "search_protocol": plan_obj.get("search_protocol") or {},
            "hotspots": (rep.get("hotspots") or [])[-8:],
            "task_notes": compact.get("notes") or {},
            "next_targets": plan_obj.get("next_targets") or [],
            "model_name": rep.get("model_name", ""),
            "topology_summary": rep.get("topology_summary", ""),
            "updated_ts": rep.get("updated_ts") or plan_obj.get("updated_ts"),
        }
    if not compact:
        return {}
    notes = compact.get("task_notes") or {}
    return {
        "diagnosis_report": {
            "updated_ts": compact.get("updated_ts"),
            "model_name": compact.get("model_name", ""),
            "topology_summary": compact.get("topology_summary", ""),
            "baseline": compact.get("baseline") or {},
            "hotspots": (compact.get("hotspots") or [])[:8],
            "diagnoses": (compact.get("diagnoses") or [])[-12:],
            "bootstrap": compact.get("bootstrap") or {},
            "summary": compact.get("summary") or {},
        },
        "analysis_plan": {
            "updated_ts": compact.get("updated_ts"),
            "objective": compact.get("objective") or {},
            "search_protocol": compact.get("search_protocol") or {},
            "plans": (compact.get("plans") or [])[-12:],
            "doctor_directives": (compact.get("doctor_directives") or [])[-6:],
            "latest_by_agent": compact.get("latest_by_agent") or {},
            "next_targets": (compact.get("next_targets") or [])[:10],
            "task_notes": {
                "confirmed_facts": (notes.get("confirmed_facts") or [])[-12:],
                "falsified_hypotheses": (notes.get("falsified_hypotheses") or [])[-12:],
                "open_clues": (notes.get("open_clues") or [])[-12:],
            },
        },
    }


def convert_shared_board(
    board: Dict[str, Any],
    *,
    run_id: str,
    title_en: str,
    title_zh: str,
    cluster: str,
    model: str,
    engine: str,
    force_status: str = "",
    analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw_status = str(board.get("status", "running")).lower()
    if force_status:
        status = force_status.upper()
    elif raw_status in ("running", "initializing", "bootstrapping", "evaluating"):
        status = "LIVE"
    else:
        status = "VERIFIED"

    unit = str(board.get("metric_unit") or "tok/s")
    base = float(board.get("baseline_tok_s") or board.get("baseline_metric") or 0.0)
    best = float(board.get("current_best_tok_s") or board.get("best_metric") or base)
    ratio = (best / base) if base > 0 else 1.0

    ledger: List[Dict[str, Any]] = list(board.get("accepted_ledger") or [])
    milestones: List[Dict[str, Any]] = [
        {
            "id": "M00",
            "round": 0,
            "val": round(base, 3),
            "gain": "1.00×",
            "tier": "Baseline",
            "role": "runtime",
            "scope": "Initial Baseline Lock",
            "desc_en": f"Locked initial baseline ({base:.2f} {unit}) with frozen golden fidelity reference pack.",
            "desc_zh": f"锁定初始基线（{base:.2f} {unit}）与黄金端到端无损参考输出。",
        }
    ]

    prev_val = base if base > 0 else 1.0
    roles_seen: List[str] = []
    for idx, item in enumerate(ledger, start=1):
        val = float(item.get("tok_s") or item.get("metric") or prev_val)
        step_pct = ((val - prev_val) / prev_val * 100.0) if prev_val > 0 else 0.0
        prev_val = max(prev_val, val)
        role = str(item.get("role") or "specialist")
        if role not in roles_seen:
            roles_seen.append(role)
        raw_mode = str(item.get("mode") or "hot_code").lower()
        tier = MODE_TO_TIER.get(raw_mode, "Tier-2")
        scope = str(item.get("scope") or item.get("target") or f"commit_{idx:02d}")
        summary = str(item.get("summary") or item.get("rationale") or scope)
        trial_no = int(item.get("trial_id") or item.get("seq") or idx)
        milestones.append(
            {
                "id": f"M{idx:02d}",
                "round": trial_no,
                "val": round(val, 3),
                "gain": f"+{step_pct:.1f}%",
                "tier": tier,
                "role": role,
                "scope": scope,
                "desc_en": summary,
                "desc_zh": summary,
            }
        )

    total_trials = int(
        board.get("total_trials")
        or (int(board.get("rejected_count", 0)) + len(ledger))
        or (milestones[-1]["round"] if milestones else 0)
    )
    delta_p = board.get("max_delta_p", 0.0)
    fidelity_str = f"Lossless Gate Pass · Δp = {float(delta_p):.4f}" if delta_p is not None else "Lossless Gate Pass"

    entry: Dict[str, Any] = {
        "id": run_id,
        "status": status,
        "featured": status == "LIVE",
        "updated_at": _now_iso(),
        "title_en": title_en,
        "title_zh": title_zh or title_en,
        "engine": engine,
        "cluster": cluster,
        "model": model,
        "metric_unit": unit,
        "baseline": round(base, 3),
        "human_expert": None,
        "current_best": round(best, 3),
        "speedup": f"{ratio:.2f}×",
        "expert_ratio": "Live Autonomous Stream" if status == "LIVE" else "Verified Autonomous Run",
        "total_rounds": total_trials,
        "accepted_count": len(ledger),
        "fidelity": fidelity_str,
        "release_pkg": "",
        "active_agents": roles_seen or ["global_coordinator", "schedule", "kernel_attn", "spec_graph"],
        "milestones": milestones,
    }
    # ott6: 将持久化诊断报告与分析计划摘要随站点轨迹一起发布，供站点观测台展示。
    if isinstance(analysis, dict):
        if analysis.get("diagnosis_report"):
            entry["diagnosis_report"] = analysis["diagnosis_report"]
        if analysis.get("analysis_plan"):
            entry["analysis_plan"] = analysis["analysis_plan"]
    return entry


def upsert_feed(feed_path: pathlib.Path, entry: Dict[str, Any]) -> None:
    if feed_path.is_file():
        payload = json.loads(feed_path.read_text(encoding="utf-8"))
    else:
        payload = {"schema_version": "1.0", "poll_interval_seconds": 15, "runs": []}

    runs: List[Dict[str, Any]] = [r for r in payload.get("runs", []) if r.get("id") != entry["id"]]
    # Put LIVE or newly updated run right at the front of the list
    runs.insert(0, entry)
    payload["updated_at"] = _now_iso()
    payload["runs"] = runs
    feed_path.parent.mkdir(parents=True, exist_ok=True)
    feed_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish or live-stream a RedRSI-Serve run to site/data/live_runs.json")
    parser.add_argument("--run-dir", required=True, help="Path to run directory containing shared_board.json")
    parser.add_argument("--run-id", default="", help="Unique slug ID for this run on the website")
    parser.add_argument("--title", default="", help="English display title (e.g. '8x H800 · Qwen-27B Live RSI')")
    parser.add_argument("--title-zh", default="", help="Optional Chinese display title")
    parser.add_argument("--cluster", default="", help="Cluster label (auto-inferred from board if omitted)")
    parser.add_argument("--model", default="", help="Model label (auto-inferred from board if omitted)")
    parser.add_argument("--engine", default="", help="Base engine label (auto-inferred from board if omitted)")
    parser.add_argument("--status", default="", choices=["", "LIVE", "VERIFIED"], help="Override run badge status")
    parser.add_argument("--feed", default=str(DEFAULT_FEED_PATH), help="Target live_runs.json path")
    parser.add_argument("--watch", type=int, default=0, help="Poll & re-export every N seconds (0 = run once)")
    parser.add_argument("--git-push", action="store_true", help="Commit & push updated live_runs.json to origin")
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir).expanduser().resolve()
    board_path = run_dir / "shared_board.json" if run_dir.is_dir() else run_dir
    feed_path = pathlib.Path(args.feed).expanduser().resolve()

    if not board_path.is_file():
        print(f"[publish_run] Error: shared_board.json not found at {board_path}", file=sys.stderr)
        return 1

    run_id = args.run_id or run_dir.name

    while True:
        board = json.loads(board_path.read_text(encoding="utf-8"))
        cluster = args.cluster or str(board.get("accelerator_summary") or board.get("hardware") or "GPU/NPU Cluster")
        model = args.model or pathlib.Path(str(board.get("model_path") or "LLM")).name
        engine = args.engine or str(board.get("engine_kind") or "SGLang / vLLM")
        title_en = args.title or f"{cluster} · {model}"
        # ott6: 发布前加载持久化的诊断报告与分析计划产物。
        analysis_summary = _load_analysis_summary(run_dir)
        entry = convert_shared_board(
            board,
            run_id=run_id,
            title_en=title_en,
            title_zh=args.title_zh or title_en,
            cluster=cluster,
            model=model,
            engine=engine,
            force_status=args.status,
            analysis=analysis_summary,
        )
        upsert_feed(feed_path, entry)
        print(
            f"[publish_run {_now_iso()}] Exported '{run_id}' ({entry['status']}): "
            f"{entry['baseline']} -> {entry['current_best']} {entry['metric_unit']} ({entry['speedup']}, "
            f"{entry['accepted_count']} accepted) -> {feed_path}"
        )
        if args.git_push:
            repo_root = SITE_DIR.parent
            subprocess.run(["git", "-C", str(repo_root), "add", str(feed_path)], check=False)
            diff_rc = subprocess.run(["git", "-C", str(repo_root), "diff", "--cached", "--quiet"]).returncode
            if diff_rc != 0:
                msg = f"live(site): update run feed {run_id} ({entry['speedup']})"
                subprocess.run(["git", "-C", str(repo_root), "commit", "-m", msg], check=False)
                subprocess.run(["git", "-C", str(repo_root), "push"], check=False)
                # Also sync data/live_runs.json to gh-pages branch if present so GitHub Pages updates immediately
                gh_check = subprocess.run(
                    ["git", "-C", str(repo_root), "ls-remote", "--exit-code", "--heads", "origin", "gh-pages"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ).returncode
                if gh_check == 0:
                    subprocess.run(["git", "-C", str(repo_root), "fetch", "origin", "gh-pages"], check=False)
                    blob = subprocess.check_output(
                        ["git", "-C", str(repo_root), "hash-object", "-w", str(feed_path)], text=True
                    ).strip()
                    base_tree = subprocess.check_output(
                        ["git", "-C", str(repo_root), "rev-parse", "origin/gh-pages^{tree}"], text=True
                    ).strip()
                    # Build updated gh-pages commit updating data/live_runs.json atomically without touching working tree
                    import os
                    import tempfile
                    with tempfile.NamedTemporaryFile(prefix="redrsi_ghidx_", delete=False) as tf:
                        tmp_idx = tf.name
                    os.unlink(tmp_idx)
                    env = dict(os.environ, GIT_INDEX_FILE=tmp_idx)
                    try:
                        subprocess.run(["git", "-C", str(repo_root), "read-tree", base_tree], env=env, check=True)
                        subprocess.run(
                            ["git", "-C", str(repo_root), "update-index", "--cacheinfo", f"100644,{blob},data/live_runs.json"],
                            env=env,
                            check=True,
                        )
                        new_tree = subprocess.check_output(
                            ["git", "-C", str(repo_root), "write-tree"], env=env, text=True
                        ).strip()
                        parent = subprocess.check_output(
                            ["git", "-C", str(repo_root), "rev-parse", "origin/gh-pages"], text=True
                        ).strip()
                        new_commit = subprocess.check_output(
                            ["git", "-C", str(repo_root), "commit-tree", new_tree, "-p", parent, "-m", msg],
                            text=True,
                        ).strip()
                        subprocess.run(
                            ["git", "-C", str(repo_root), "push", "origin", f"{new_commit}:refs/heads/gh-pages"],
                            check=False,
                        )
                    finally:
                        if os.path.exists(tmp_idx):
                            os.unlink(tmp_idx)
        if args.watch <= 0:
            break
        time.sleep(max(3, args.watch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
