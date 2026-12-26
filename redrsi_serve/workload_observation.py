"""Passive sampled worker evidence from native SGLang / vLLM logs.

These observations guide investigation. They do not change a measurement or
prove complete graph coverage, hardware utilization or exact request routing.
"""

from __future__ import annotations

import datetime
import pathlib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


_TAIL_SCAN_BYTES = 32 * 1024 * 1024
_HEADER_RE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)([^\]]*)\]")
_TP_RE = re.compile(r"\bTP(\d+)\b")
_DP_RE = re.compile(r"\bDP(\d+)\b")
_NEW_TOKEN_RE = re.compile(r"#new-token:\s*(\d+)")
_GRAPH_TRUE_RE = re.compile(r"cuda graph:\s*True\b")
_GRAPH_FALSE_RE = re.compile(r"cuda graph:\s*False\b")
_QUEUE_GAUGES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"#running-req:\s*(\d+)"), "max_logged_running"),
    (re.compile(r"#queue-req:\s*(\d+)"), "max_logged_queue"),
)

# vLLM V1 LoggingStatLogger.log() prints (after the Python logging prefix and
# timestamp) an optional "Engine NNN: " / "N Engines Aggregated: " prefix and
# then comma-separated fields such as "Avg prompt throughput: 1.0 tokens/s,
# Running: 2 reqs, Waiting: 3 reqs, ...".  Its default datefmt is
# "%m-%d %H:%M:%S", i.e. there is no year in the line; resolve it against the
# measurement window below.  Source checked against vLLM main at
# vllm/v1/metrics/loggers.py:347-351 and vllm/logger.py:27-35.
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_VLLM_HEAD_RE = re.compile(
    r"\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+"
    r"(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})\s+"
    r"\[[^\]]+\]\s+(.*)$"
)
_VLLM_PREFIX_RE = re.compile(
    r"^(?:(?P<aggregate>\d+)\s+Engines Aggregated|Engine\s+(?P<engine>\d+))\s*:\s*(?P<body>.*)$"
)
_VLLM_PROMPT_RE = re.compile(r"\bAvg prompt throughput:\s*([0-9]+(?:\.[0-9]+)?)\s+tokens/s")
_VLLM_GENERATION_RE = re.compile(r"\bAvg generation throughput:\s*([0-9]+(?:\.[0-9]+)?)\s+tokens/s")
_VLLM_RUNNING_RE = re.compile(r"\bRunning:\s*(\d+)\s+reqs")
_VLLM_WAITING_RE = re.compile(r"\bWaiting:\s*(\d+)\s+reqs")
_VLLM_DEFERRED_RE = re.compile(r"\bDeferred:\s*(\d+)\s+reqs")
_VLLM_FINISHED_RE = re.compile(r"\bFinished:\s*(\d+)\s+reqs")
_VLLM_PREEMPTIONS_RE = re.compile(r"\bPreemptions:\s*(\d+)")
_VLLM_KV_RE = re.compile(r"\b(?:GPU|NPU|[A-Za-z0-9_]+) KV cache usage:\s*([0-9]+(?:\.[0-9]+)?)\s*%")
_VLLM_PREFIX_HIT_RE = re.compile(r"(?<!External )\bPrefix cache hit rate:\s*([0-9]+(?:\.[0-9]+)?)\s*%")


def _read_log_tail(path: pathlib.Path, max_bytes: int = _TAIL_SCAN_BYTES) -> Tuple[str, bool]:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        offset = max(0, size - max_bytes)
        handle.seek(offset)
        text = handle.read().decode(errors="replace")
    return text, offset > 0


def _empty_worker_stats() -> Dict[str, int]:
    return {
        "prefill_log_events": 0,
        "logged_new_tokens": 0,
        "decode_log_events": 0,
        "decode_graph_true": 0,
        "decode_graph_false": 0,
        "max_logged_running": 0,
        "max_logged_queue": 0,
    }


def _empty_vllm_worker_stats() -> Dict[str, Any]:
    return {
        "stat_log_events": 0,
        "max_logged_running": 0,
        "max_logged_queue": 0,
        "max_deferred": 0,
        "max_prompt_throughput_tps": 0.0,
        "max_generation_throughput_tps": 0.0,
        "max_kv_cache_usage_pct": 0.0,
        "max_prefix_cache_hit_rate_pct": 0.0,
        "finished_logged": 0,
        "preemptions_logged": 0,
    }


def _vllm_window_timestamp(
    match: re.Match[str], started_ts: float, finished_ts: float
) -> Optional[float]:
    """Resolve vLLM's year-less mm-dd timestamp to the nearest year around the window."""
    month, day, hour, minute, second = (int(match.group(i)) for i in range(1, 6))
    midpoint = (started_ts + finished_ts) / 2.0
    anchor_year = datetime.datetime.fromtimestamp(midpoint).year
    candidates: List[float] = []
    for year in (anchor_year - 1, anchor_year, anchor_year + 1):
        try:
            candidates.append(
                datetime.datetime(year, month, day, hour, minute, second).timestamp()
            )
        except ValueError:
            continue
    if not candidates:
        return None
    return min(candidates, key=lambda ts: abs(ts - midpoint))


def observe_vllm_workers(
    paths: Iterable[object],
    started_ts: float,
    finished_ts: float,
    *,
    single_replica: bool = False,
) -> Dict[str, Any]:
    """Summarize vLLM V1 scheduler-stat log lines inside ``[started_ts, finished_ts]``.

    vLLM has no SGLang-style Prefill/Decode batch lines.  Its default INFO stats
    line is emitted once per ``VLLM_LOG_STATS_INTERVAL`` (10 s by default) and
    reports cumulative-in-window counters for running/waiting requests, plus
    throughput and cache usage.  Short measurement windows can therefore have
    no matching sample; that is reported as ``no_matching_log_samples``.

    Per-engine lines (``Engine NNN:``) become workers ``engine_NNN``.  An
    explicit ``N Engines Aggregated:`` line becomes worker ``aggregated`` and
    is not presented as one physical engine.
    """
    stats: Dict[str, Dict[str, Any]] = {}
    used_files: List[str] = []
    truncated = False

    for raw_path in paths:
        path = pathlib.Path(str(raw_path))
        try:
            text, was_truncated = _read_log_tail(path)
        except OSError:
            continue
        truncated = truncated or was_truncated

        found = False
        for raw_line in text.splitlines():
            line = _ANSI_RE.sub("", raw_line)
            head = _VLLM_HEAD_RE.search(line)
            if not head:
                continue
            timestamp = _vllm_window_timestamp(head, started_ts, finished_ts)
            if timestamp is None or not started_ts <= timestamp <= finished_ts:
                continue

            message = head.group(6).strip()
            prefix = _VLLM_PREFIX_RE.match(message)
            if not prefix:
                continue
            body = prefix.group("body")
            prompt = _VLLM_PROMPT_RE.search(body)
            generation = _VLLM_GENERATION_RE.search(body)
            running = _VLLM_RUNNING_RE.search(body)
            waiting = _VLLM_WAITING_RE.search(body)
            if not (prompt and generation and running and waiting):
                continue

            if prefix.group("engine") is not None:
                worker_key = f"engine_{int(prefix.group('engine')):03d}"
            else:
                worker_key = "aggregated"
            item = stats.setdefault(worker_key, _empty_vllm_worker_stats())
            item["stat_log_events"] += 1
            item["max_logged_running"] = max(item["max_logged_running"], int(running.group(1)))
            item["max_logged_queue"] = max(item["max_logged_queue"], int(waiting.group(1)))
            item["max_prompt_throughput_tps"] = max(
                item["max_prompt_throughput_tps"], float(prompt.group(1)))
            item["max_generation_throughput_tps"] = max(
                item["max_generation_throughput_tps"], float(generation.group(1)))
            if prefix.group("aggregate") is not None:
                item["aggregated_engine_count"] = int(prefix.group("aggregate"))
            for pattern, key, cast in (
                (_VLLM_DEFERRED_RE, "max_deferred", int),
                (_VLLM_FINISHED_RE, "finished_logged", int),
                (_VLLM_PREEMPTIONS_RE, "preemptions_logged", int),
                (_VLLM_KV_RE, "max_kv_cache_usage_pct", float),
                (_VLLM_PREFIX_HIT_RE, "max_prefix_cache_hit_rate_pct", float),
            ):
                match = pattern.search(body)
                if match:
                    value = cast(match.group(1))
                    if key.startswith("max_"):
                        item[key] = max(item[key], value)
                    else:
                        item[key] += value
            found = True

        if found:
            used_files.append(str(path))

    return {
        "status": "sampled_native_logs" if stats else "no_matching_log_samples",
        "window_start_ts": started_ts,
        "window_end_ts": finished_ts,
        "workers": stats,
        "files": used_files,
        "tail_scan_truncated": truncated,
        "scope": (
            "vLLM V1 scheduler-stat log samples inside the measurement window; "
            "year-less timestamps resolved against the window. Default log interval is "
            "10s, so short windows can have no sample. Aggregated lines are labelled. "
            "Log counters are not complete per-step coverage or device utilization."
        ),
    }


def observe_worker_logs(
    engine_kind: str,
    paths: Iterable[object],
    started_ts: float,
    finished_ts: float,
    *,
    single_replica: bool = False,
) -> Optional[Dict[str, Any]]:
    """Dispatch to the native log observer for the active serving engine."""
    kind = str(engine_kind or "").strip().lower()
    if kind == "sglang":
        return observe_sglang_workers(
            paths, started_ts, finished_ts, single_replica=single_replica
        )
    if kind in ("vllm", "vllm_ascend", "vllm-ascend"):
        return observe_vllm_workers(paths, started_ts, finished_ts)
    return None


def observe_sglang_workers(
    paths: Iterable[object],
    started_ts: float,
    finished_ts: float,
    *,
    single_replica: bool = False,
) -> Dict[str, Any]:
    """Summarize TP0 prefill/decode batch telemetry sampled inside `[started_ts, finished_ts]`."""
    stats: Dict[str, Dict[str, int]] = {}
    used_files: List[str] = []
    truncated = False

    for raw_path in paths:
        path = pathlib.Path(str(raw_path))
        try:
            text, was_truncated = _read_log_tail(path)
        except OSError:
            continue
        truncated = truncated or was_truncated

        found = False
        for line in text.splitlines():
            if "Prefill batch" not in line and "Decode batch" not in line:
                continue
            header = _HEADER_RE.match(line)
            if not header:
                continue
            # Native logs and controller share the process-local timezone.
            try:
                timestamp = datetime.datetime.strptime(
                    header.group(1), "%Y-%m-%d %H:%M:%S"
                ).timestamp()
            except (ValueError, OverflowError):
                continue
            if not started_ts <= timestamp <= finished_ts:
                continue

            meta = header.group(2)
            tp_match = _TP_RE.search(meta)
            dp_match = _DP_RE.search(meta)
            if tp_match and tp_match.group(1) != "0":
                continue
            if not dp_match and not single_replica:
                continue

            rank = dp_match.group(1) if dp_match else "0"
            item = stats.setdefault(rank, _empty_worker_stats())

            if "Prefill batch" in line:
                item["prefill_log_events"] += 1
                tok_match = _NEW_TOKEN_RE.search(line)
                if tok_match:
                    item["logged_new_tokens"] += int(tok_match.group(1))
            else:
                item["decode_log_events"] += 1
                if _GRAPH_TRUE_RE.search(line):
                    item["decode_graph_true"] += 1
                if _GRAPH_FALSE_RE.search(line):
                    item["decode_graph_false"] += 1

            for pattern, key in _QUEUE_GAUGES:
                gauge_match = pattern.search(line)
                if gauge_match:
                    item[key] = max(item[key], int(gauge_match.group(1)))
            found = True

        if found:
            used_files.append(str(path))

    loads = [entry["logged_new_tokens"] for entry in stats.values() if entry["logged_new_tokens"] > 0]
    load_ratio = round(max(loads) / min(loads), 3) if len(loads) > 1 else None
    return {
        "status": "sampled_native_logs" if stats else "no_matching_log_samples",
        "window_start_ts": started_ts,
        "window_end_ts": finished_ts,
        "workers": stats,
        "files": used_files,
        "positive_load_max_min_ratio": load_ratio,
        "tail_scan_truncated": truncated,
        "scope": (
            "TP0 log samples at 1s resolution, using controller local timezone. "
            "Boundary events may be absent; workload imbalance is observed, not its cause. "
            "Decode graph samples are not complete coverage or device utilization."
        ),
    }
