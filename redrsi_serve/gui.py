"""ott6-modified: Zero-Dependency Bilingual (EN Default + Instant ZH Toggle) Terminal ANSI Kanban TUI (`redrsi_serve/gui.py`).

Pure terminal visualization (`./redrsi-serve tui` / `./redrsi-serve gui [--lang en|zh] [--once]`):
- Zero external pip dependencies; pure Python ANSI terminal dashboard.
- Defaults to English (`en`), switchable at launch via `--lang zh` or live via `[L]` hotkey.
- Online specialist agent hot-plugging uses a lightweight local file queue (`control_inbox.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import select
import sys
import time
from typing import Any, Dict, List, Optional

# ott6: 新增导入：读取运行级分析报告/诊断计划并在终端 TUI 中展示。
from redrsi_serve.analysis_artifacts import compact_analysis_for_ui, load_analysis_artifacts


I18N_TUI: Dict[str, Dict[str, str]] = {
    "en": {
        "title": "RedRSI-Serve · Multi-Agent Serving Optimization Terminal",
        "status": "Status",
        "stop_reason": "Stop Reason",
        "wall": "Elapsed",
        "target": "Target",
        "llm_load": "Solver LLM",
        "throughput": "Throughput",
        "full_batch": "Batch E2E",
        "fast_probe": "FastProbe",
        "roofline": "Roofline SOL",
        "ceiling": "Ceiling",
        "stop_at": "Stop @",
        "accel_lock": "Task Scheduler",
        "locked_by": "LOCKED by",
        "idle_lock": "IDLE (ready for next hot-swap / cached candidate)",
        "ready_q": "ReadyQ",
        "eval_occ": "Dev. Busy (Eval Lock)",
        "dev_samples": "Device SM/AICore samples: mean",
        "idle_frac": "Idle sample fraction",
        "sample_age": "Sample age",
        "q_policy": "Task Scheduling: time-aware SJF + aging | Pending",
        "profile": "Profiler",
        "merged": "merged updates",
        "cpu_pre": "Async CPU prechecks",
        "no_ready": "No-ready bubble",
        "total": "total",
        "wait": "wait",
        "est_svc": "est. eval",
        "waterfall": "Waterfall",
        "stage_share": "Stage Share: Prefill",
        "decode": "Decode",
        "last_autoscale": "Last Role Adaptation",
        "agents_hdr": "[Adaptive Multi-Agent Workflow Pool ({n} Active) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]",
        "hotspots_hdr": "[Live Hardware Kernel Hotspots]",
        "accepted_hdr": "[Accepted Lossless Optimizations (E2E Fidelity Gate Passed): {n}]",
        "none_accepted": "(No candidate accepted yet — establishing lossless improvements...)",
        "rejected_hdr": "[Zero-Trust Blocked / Auto-Reverted Trials: {n} (No-Gain Streak: {s})]",
        # ott6: 新增 TUI 分析报告/诊断计划展示标签
        "analysis_hdr": "[Analysis Report & Diagnosis Plan]",
        "analysis_bottleneck": "Bottleneck",
        "analysis_latest_diag": "Latest Diagnosis",
        "analysis_directive": "Doctor Directive",
        "analysis_latest_plans": "Latest Plans",
        "analysis_open_clues": "Open Clues",
        "analysis_bootstrap": "Bootstrap",
        "analysis_none": "(no analysis report yet)",
        "footer": "[L] Switch Language (EN/中文)  |  [Q / Ctrl+C] Detach TUI (daemon keeps running)  |  Stop: ./redrsi-serve stop",
    },
    "zh": {
        "title": "RedRSI-Serve · 多智能体推理服务自进化终端看板",
        "status": "状态",
        "stop_reason": "停止原因",
        "wall": "已运行",
        "target": "目标模型",
        "llm_load": "驱动大模型",
        "throughput": "无损吞吐",
        "full_batch": "全量耗时",
        "fast_probe": "快筛探针",
        "roofline": "Roofline SOL",
        "ceiling": "理论上限",
        "stop_at": "收敛阈值",
        "accel_lock": "验证任务调度",
        "locked_by": "独占评测中:",
        "idle_lock": "空闲待命 (随时派发下一项热更新/缓存重启候选)",
        "ready_q": "就绪队列",
        "eval_occ": "设备评测忙占比",
        "dev_samples": "硬件算力采样均值",
        "idle_frac": "空闲采样占比",
        "sample_age": "采样延迟",
        "q_policy": "调度策略: 时间感知短评测优先 (SJF) + 老化防饥饿 | 待处理",
        "profile": "剖析状态",
        "merged": "次合并更新",
        "cpu_pre": "异步 CPU 预检/编译",
        "no_ready": "队列空等气泡",
        "total": "累计",
        "wait": "等待",
        "est_svc": "预计耗时",
        "waterfall": "阶段瀑布流",
        "stage_share": "耗时占比: Prefill",
        "decode": "Decode",
        "last_autoscale": "最近角色自适应",
        "agents_hdr": "[自适应多智能体工作流池 ({n} 在役) · Profiler->Analyze->Implement->Apply->Measure->Review->Decide]",
        "hotspots_hdr": "[实时硬件算子热点剖析]",
        "accepted_hdr": "[已采纳无损优化提交 (端到端数值无损门禁通过): {n}]",
        "none_accepted": "(尚无采纳记录 — 正在并发探索第一笔无损突破...)",
        "rejected_hdr": "[零信任拦截 / 自动回滚记录: {n} (连续未晋级: {s})]",
        # ott6: 新增 TUI 分析报告/诊断计划展示标签（中文）
        "analysis_hdr": "[分析报告与诊断计划]",
        "analysis_bottleneck": "主瓶颈阶段",
        "analysis_latest_diag": "最新诊断",
        "analysis_directive": "医生指令",
        "analysis_latest_plans": "最新分析计划",
        "analysis_open_clues": "待验证线索",
        "analysis_bootstrap": "启动诊断",
        "analysis_none": "(尚无分析报告)",
        "footer": "[L] 切换中英文 (中文/EN)  |  [Q / Ctrl+C] 退出看板 (后台优化继续运行)  |  停止任务: ./redrsi-serve stop",
    },
}


def normalize_lang(lang: Optional[str] = None) -> str:
    raw = (lang or os.environ.get("REDRSI_LANG") or "en").strip().lower()
    return "zh" if raw.startswith("zh") else "en"


def append_control_command(run_dir: pathlib.Path, cmd: Dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    inbox = run_dir / "control_inbox.jsonl"
    with inbox.open("a", encoding="utf-8") as f:
        f.write(json.dumps(cmd, ensure_ascii=False) + "\n")


def render_analysis_lines(d: Dict[str, Any], t: Dict[str, str], colors: Dict[str, str], lang: str = "en") -> List[str]:
    # ott6: 新增函数：将 analysis_report/analysis_plan 摘要渲染为终端 ANSI 行（诊断、医生指令、最新计划、待验证线索）。
    a = d.get("analysis") if isinstance(d.get("analysis"), dict) else None
    if not a:
        return []
    C_RESET, C_BOLD, C_CYAN, C_GREEN, C_YELLOW = colors["reset"], colors["bold"], colors["cyan"], colors["green"], colors["yellow"]
    out: List[str] = []
    base = a.get("baseline") if isinstance(a.get("baseline"), dict) else {}
    wf = base.get("stage_waterfall") or {}
    roof = base.get("roofline") or {}
    obj = a.get("objective") or {}
    diag = a.get("diagnoses") or []
    plans = list((a.get("latest_by_agent") or {}).values()) or list(a.get("plans") or [])[-5:]
    directives = a.get("doctor_directives") or []
    notes = a.get("task_notes") or {}
    out.append(f"{C_CYAN}--------------------------------------------------------------------------------------------------{C_RESET}")
    out.append(f" {C_BOLD}{t['analysis_hdr']}{C_RESET}")
    bottleneck = base.get("primary_bottleneck_stage") or obj.get("primary_bottleneck_stage") or "-"
    sol_ceil = roof.get("sol_max_output_tok_s") or obj.get("sol_max_output_tok_s") or "-"
    stage_share = ""
    if wf.get("estimated_prefill_share_pct") is not None:
        stage_share = f" | Prefill ~{wf.get('estimated_prefill_share_pct')}% / Decode ~{wf.get('estimated_decode_share_pct')}%"
    boot = a.get("bootstrap") or {}
    boot_s = f" | {t['analysis_bootstrap']}: {boot.get('status')}" if boot.get("status") else ""
    out.append(
        f"  {t['analysis_bottleneck']}: {C_BOLD}{bottleneck}{C_RESET}{stage_share} | "
        f"SOL Ceiling: {sol_ceil} tok/s{boot_s}"
    )
    if diag:
        d0 = diag[-1]
        meta = ":".join(x for x in (
            str(d0.get("source") or ""), str(d0.get("agent_id") or d0.get("role") or ""),
            f"R{d0.get('round')}" if d0.get("round") is not None else "",
        ) if x)
        out.append(f"  {t['analysis_latest_diag']}: {C_CYAN}{meta}{C_RESET} {str(d0.get('diagnosis') or '')[:160]}")
    else:
        out.append(f"  {t['analysis_latest_diag']}: {t['analysis_none']}")
    if directives:
        dc = directives[-1]
        out.append(
            f"  {C_YELLOW}{t['analysis_directive']}{C_RESET} "
            f"[{dc.get('agent_id') or dc.get('role')} R{dc.get('round', '?')}] "
            f"{str(dc.get('diagnosis') or '')[:100]} -> {str(dc.get('next_round_directive') or '')[:120]}"
        )
    for p in plans[-4:]:
        scope = f" [{str(p.get('target_scope') or '')[:42]}]" if p.get("target_scope") else ""
        out.append(
            f"  • {str(p.get('agent_id') or p.get('role') or ''):<24} R{str(p.get('round', '?')):<3} "
            f"{str(p.get('source') or 'analyze'):<16} {str(p.get('summary') or p.get('diagnosis') or '')[:110]}{scope}"
        )
    clues = notes.get("open_clues") or []
    if clues:
        out.append(f"  {t['analysis_open_clues']}: " + " | ".join(str(c)[:90] for c in clues[-2:]))
    return out


def render_terminal_frame(d: Dict[str, Any], lang: str = "en") -> str:
    lg = normalize_lang(lang)
    t = I18N_TUI[lg]
    C_RESET, C_BOLD, C_GREEN, C_CYAN, C_YELLOW, C_RED, C_DIM = (
        "\033[0m", "\033[1m", "\033[32m", "\033[36m", "\033[33m", "\033[31m", "\033[2m"
    )
    lines: List[str] = []
    lines.append(f"{C_BOLD}{C_CYAN}=================================================================================================={C_RESET}")
    topo = d.get("topology_summary") or f"{d.get('tp_size')}x {d.get('gpu_name')}"
    lang_badge = "EN" if lg == "en" else "中文"
    status_str = str(d.get("status", "init"))
    status_low = status_str.lower()
    raw_wall = float(d.get("wall_sec") or 0.0)
    started_ts = float(d.get("started_ts") or 0.0)
    if started_ts > 0 and status_low in ("initializing", "booting", "running"):
        live_wall = round(max(raw_wall, time.time() - started_ts), 1)
    else:
        live_wall = round(raw_wall, 1)
    status_col = C_RED if status_low == "stopped_error" else (C_GREEN if status_low == "running" else C_YELLOW)
    lines.append(
        f"{C_BOLD} {t['title']}{C_RESET} [{lang_badge}]  |  "
        f"{t['status']}: {status_col}{status_str.upper()}{C_RESET}  |  {t['wall']}: {live_wall}s"
    )
    ds = d.get("deepseek_telemetry") or {}
    lines.append(
        f" {t['target']}: {C_BOLD}{d.get('model_name')}{C_RESET} ({topo})  |  "
        f"{t['llm_load']}: {C_CYAN}{ds.get('running_reqs', 0)}/{ds.get('max_running_reqs', 32)} reqs{C_RESET} "
        f"(Wait:{ds.get('waiting_reqs', 0)} Gen:{ds.get('server_gen_tok_s', 0)} tok/s KV:{ds.get('kv_usage_pct', 0)}%)"
    )
    stop_reason = str(d.get("stop_reason") or "").strip()
    if stop_reason:
        r_col = C_RED if status_low == "stopped_error" else C_YELLOW
        lines.append(f" {C_BOLD}{t['stop_reason']}:{C_RESET} {r_col}{stop_reason[:140]}{C_RESET}")
    lines.append(f"{C_CYAN}--------------------------------------------------------------------------------------------------{C_RESET}")

    base_t = float(d.get("baseline_tok_s") or 0.0)
    best_t = float(d.get("current_best_tok_s") or 0.0)
    gain = float(d.get("cumulative_speedup_pct") or 0.0)
    mult = (best_t / base_t) if (base_t > 0 and best_t > 0) else 1.0
    sol = float(d.get("sol_ratio_pct") or 0.0)
    rf = d.get("roofline") or {}
    bar_w = 24
    filled = max(0, min(bar_w, int(round((sol / 100.0) * bar_w))))
    bar = "#" * filled + "-" * (bar_w - filled)

    lines.append(
        f" {C_BOLD}{t['throughput']}:{C_RESET} {base_t:.2f} -> {C_GREEN}{C_BOLD}{best_t:.2f} tok/s ({mult:.2f}x | {gain:+.2f}%){C_RESET}   "
        f"{t['full_batch']}: {d.get('baseline_ms', 0):.0f} -> {d.get('current_best_ms', 0):.0f} ms   "
        f"{t['fast_probe']}: {d.get('best_probe_ms', 0):.0f} ms"
    )
    lines.append(
        f" {C_BOLD}{t['roofline']}:{C_RESET} [{C_GREEN}{bar}{C_RESET}] {C_BOLD}{sol:.1f}%{C_RESET} "
        f"({t['ceiling']}: {rf.get('sol_max_output_tok_s', '-')} tok/s | {t['stop_at']} {d.get('sol_stop_target_pct', 88)}%)"
    )

    gl = d.get("gpu_lock") or {}
    lock_str = (
        f"{C_YELLOW}{C_BOLD}{t['locked_by']} {gl.get('holder')}{C_RESET} [{gl.get('stage', '')}] ({gl.get('target_scope', '')[:36]})"
        if gl.get("locked")
        else f"{C_DIM}{t['idle_lock']}{C_RESET}"
    )
    lines.append(
        f" {C_BOLD}{t['accel_lock']}:{C_RESET} {lock_str}  |  {t['ready_q']}: {gl.get('ready_queue_depth', 0)}  |  "
        f"{t['eval_occ']}: {gl.get('gpu_busy_ratio_pct', 0)}%"
    )
    scheduling = gl.get("scheduler") or {}
    hardware = d.get("hardware_utilization") or {}
    if hardware.get("available"):
        lines.append(
            f" {t['dev_samples']}: {hardware.get('mean_sampled_gpu_busy_pct')}% | "
            f"{t['idle_frac']}: {hardware.get('idle_device_sample_fraction')} | "
            f"{t['sample_age']}: {hardware.get('sample_age_sec')}s"
        )
    if scheduling:
        profile = scheduling.get("profile") or {}
        lines.append(
            f" {t['q_policy']}: {scheduling.get('pending_requests', 0)} | "
            f"{t['profile']}: {profile.get('state', 'ready')} ({profile.get('coalesced_accepts', 0)} {t['merged']})"
        )
        lines.append(
            f" {t['cpu_pre']}: {scheduling.get('cpu_prechecks_pending', 0)} | "
            f"{t['no_ready']}: {scheduling.get('no_ready_streak_sec', 0):.1f}s "
            f"({t['total']} {scheduling.get('no_ready_total_sec', 0):.1f}s)"
        )
        for task in (scheduling.get("ready") or [])[:6]:
            lines.append(
                f"   {task.get('agent_id')}: {task.get('class')} | {t['wait']} {task.get('wait_sec', 0):.1f}s "
                f"| {t['est_svc']} {task.get('estimated_service_sec', 0):.1f}s | {task.get('req_id')}"
            )
        if scheduling.get("error"):
            lines.append(f" {C_RED}Scheduler: {scheduling['error']}{C_RESET}")

    wf = d.get("stage_waterfall") or {}
    if wf.get("single_req_ttft_ms"):
        lines.append(
            f" {C_BOLD}{t['waterfall']}:{C_RESET} 1-Req TTFT={wf.get('single_req_ttft_ms')}ms  TPOT={wf.get('single_req_tpot_ms')}ms/tok  |  "
            f"{t['stage_share']} ~{wf.get('estimated_prefill_share_pct')}% / {t['decode']} ~{wf.get('estimated_decode_share_pct')}% "
            f"({wf.get('primary_bottleneck_stage')})"
        )
    lines.append(f"{C_CYAN}--------------------------------------------------------------------------------------------------{C_RESET}")
    fevs = d.get("fleet_events") or []
    fleet_tail = f"  |  {t['last_autoscale']}: {fevs[-1]['op']} {fevs[-1]['agent_id']}" if fevs else ""
    visible_agents = [
        ag for ag in (d.get("agents") or [])
        if not (ag.get("agent_id") == "agent_bootstrap" and status_low not in ("initializing", "booting", "init"))
        and str(ag.get("state") or "").lower() != "bootstrap_complete"
    ]
    active_agents_cnt = sum(
        1 for ag in visible_agents
        if str(ag.get("state") or "").lower() not in ("stopped", "removed", "pruned", "bootstrap_complete")
    )
    lines.append(f" {C_BOLD}{t['agents_hdr'].format(n=active_agents_cnt)}{C_RESET}{fleet_tail}")
    for ag in visible_agents:
        st = str(ag.get("state") or "")
        col = (
            C_YELLOW
            if ("gpu" in st or "repair" in st or "doctor" in st)
            else (C_GREEN if ("accept" in st or "adopted" in st) else (C_DIM if ("standby" in st or st == "stopped") else C_CYAN))
        )
        spd = f"{ag.get('llm_tok_s', 0):>5.1f}t/s ({ag.get('last_think_sec', 0):>4.1f}s)"
        tag = "[DYN]" if ag.get("hot_plugged") else "     "
        tgt_raw = str(ag.get("target") or ag.get("detail") or "").strip()
        tgt_disp = (tgt_raw[:29] + "…") if len(tgt_raw) > 30 else tgt_raw
        lines.append(
            f"  • {ag.get('agent_id', ''):<26}{tag} [{ag.get('role', ''):<18}] "
            f"{col}{st:<20}{C_RESET} {spd} ({ag.get('accepts', 0)}/{ag.get('submissions', 0)}) | {tgt_disp}"
        )

    # ott6: 在 TUI 中插入分析报告与诊断计划摘要（若运行产物存在）。
    lines.extend(render_analysis_lines(
        d, t,
        {"reset": C_RESET, "bold": C_BOLD, "cyan": C_CYAN, "green": C_GREEN, "yellow": C_YELLOW},
        lang=lg,
    ))

    hotspots = d.get("hotspots") or []
    if hotspots:
        lines.append(f"{C_CYAN}--------------------------------------------------------------------------------------------------{C_RESET}")
        lines.append(f" {C_BOLD}{t['hotspots_hdr']}{C_RESET}")
        for h in hotspots[:5]:
            lines.append(
                f"  • {str(h.get('kernel') or '')[:64]:<64}  {C_BOLD}{h.get('share_pct', 0):>5.1f}%{C_RESET} ({h.get('self_ms', 0)} ms)"
            )

    lines.append(f"{C_CYAN}--------------------------------------------------------------------------------------------------{C_RESET}")
    acc = d.get("accepted_ledger") or []
    lines.append(f" {C_BOLD}{t['accepted_hdr'].format(n=len(acc))}{C_RESET}")
    for a in acc[-6:]:
        lines.append(
            f"  {C_GREEN}✓ #{a['seq_id']:<2} [{a['git_commit']}]{C_RESET} {a['agent_id']:<18} "
            f"{a['apply_mode']:<14} ({a['gpu_eval_sec']:>5.1f}s) -> {C_GREEN}{a['after_tok_s']} tok/s ({a['speedup_pct']:+.2f}%){C_RESET} | {a['target_scope'][:34]}"
        )
    if not acc:
        lines.append(f"  {C_DIM}{t['none_accepted']}{C_RESET}")

    rej = d.get("rejected_recent") or []
    lines.append(f" {C_BOLD}{t['rejected_hdr'].format(n=d.get('rejected_count', 0), s=d.get('consecutive_gpu_no_gain', 0))}{C_RESET}")
    for r in rej[-6:]:
        lines.append(
            f"  {C_RED}✗ #{r['seq_id']:<2}{C_RESET} {r['agent_id']:<18} {r['apply_mode']:<16} ({r['gpu_eval_sec']:>5.1f}s) | "
            f"{str(r.get('reject_reason') or '').splitlines()[0][:54]}"
        )
    lines.append(f"{C_CYAN}=================================================================================================={C_RESET}")
    lines.append(f" {C_DIM}{t['footer']}{C_RESET}")
    return "\n".join(lines)


def resolve_board_file(run_dir: Optional[str]) -> pathlib.Path:
    if run_dir:
        p = pathlib.Path(run_dir)
        return p if p.name == "shared_board.json" else (p / "shared_board.json")
    repo_runs = pathlib.Path(__file__).resolve().parents[1] / "runs" / "latest" / "shared_board.json"
    for cand in (
        pathlib.Path("runs/latest/shared_board.json"),
        repo_runs,
    ):
        if cand.is_file():
            return cand
    # Fallback: latest modified directory under ./runs
    runs_dir = pathlib.Path("runs")
    if runs_dir.is_dir():
        boards = sorted(runs_dir.glob("*/shared_board.json"), key=lambda x: x.stat().st_mtime, reverse=True)
        if boards:
            return boards[0]
    raise FileNotFoundError("Could not locate active shared_board.json; pass --run-dir <path> or run `./redrsi-serve demo`")


def _poll_keypress(timeout_sec: float) -> Optional[str]:
    if not sys.stdin.isatty():
        time.sleep(timeout_sec)
        return None
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_attr = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            rlist, _, _ = select.select([sys.stdin], [], [], timeout_sec)
            if rlist:
                return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)
    except Exception:
        time.sleep(timeout_sec)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RedRSI-Serve Live Bilingual Terminal TUI")
    ap.add_argument("--run-dir", default="", help="Run directory containing shared_board.json")
    ap.add_argument("--lang", default="", choices=["", "en", "zh"], help="Display language: 'en' (default) or 'zh' (Chinese)")
    ap.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    ap.add_argument("--interval", type=float, default=1.2, help="Refresh interval seconds")
    args = ap.parse_args(argv)

    active_lang = normalize_lang(args.lang)
    board_fp = resolve_board_file(args.run_dir or None)
    # ott6: 新增展示缓存：每 3 秒重读运行目录分析产物并注入 TUI 数据，避免每次刷新都扫描全部轮次目录。
    _analysis_cache: Dict[str, Any] = {"ts": 0.0, "payload": None}
    try:
        while True:
            if board_fp.is_file():
                try:
                    data = json.loads(board_fp.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    data = None
                if data is not None:
                    if not isinstance(data.get("analysis"), dict):
                        now_mono = time.monotonic()
                        if _analysis_cache["payload"] is None or now_mono - _analysis_cache["ts"] > 3.0:
                            try:
                                _analysis_cache["payload"] = compact_analysis_for_ui(load_analysis_artifacts(board_fp.parent))
                            except Exception:
                                _analysis_cache["payload"] = {}
                            _analysis_cache["ts"] = now_mono
                        if _analysis_cache["payload"]:
                            data["analysis"] = _analysis_cache["payload"]
                    frame = render_terminal_frame(data, lang=active_lang)
                    if args.once:
                        print(frame, flush=True)
                        return 0
                    sys.stdout.write("\033[2J\033[H" + frame + "\n")
                    sys.stdout.flush()
            elif args.once:
                raise FileNotFoundError(f"Board file not found: {board_fp}")
            ch = _poll_keypress(args.interval)
            if ch in ("l", "L"):
                active_lang = "zh" if active_lang == "en" else "en"
            elif ch in ("q", "Q", "\x03"):
                print("\nDetached RedRSI-Serve Terminal TUI.", flush=True)
                return 0
    except KeyboardInterrupt:
        print("\nDetached RedRSI-Serve Terminal TUI.", flush=True)
        return 0
