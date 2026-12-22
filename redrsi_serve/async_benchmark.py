"""Bounded HTTP inference concurrency without a Python thread per request.

Streaming latency instrumentation (红藤 3.0 §4.4.5):
``run_requests`` consumes Server-Sent Events (SSE) from both SGLang ``/generate`` and
OpenAI-compatible ``/v1/completions``.  Per request it records the *observable* first-token
timestamp, identical-timestamp chunk boundaries and final token count.  It never invents a
per-token timestamp for a merged chunk: when token boundaries are unavailable, ITL p99 is
reported as unavailable with an explicit reason instead of a fabricated value.
"""

from __future__ import annotations

import asyncio
import bisect
import collections
import contextlib
import hashlib
import json
import math
import secrets
import time
from typing import Any, AsyncIterator, Counter, Dict, List, Optional, Sequence, Tuple


class InferenceHTTPError(RuntimeError):
    """Preserve the response code even when the server sends no JSON body."""

    def __init__(self, status: int):
        super().__init__(f"Inference HTTP status {status}")
        self.status = status


def _failure_fields(exc: Exception) -> Dict[str, Any]:
    # Preserve provenance at the transport boundary. A local deadline on its own
    # cannot distinguish an overloaded model server from a stalled connection.
    fields = {"error": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__}
    if isinstance(exc, InferenceHTTPError):
        fields.update(http_status=exc.status, error_type=f"HTTP_{exc.status}")
    elif isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        fields["error_type"] = "timeout_unattributed"
    elif isinstance(exc, (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError)):
        fields["error_type"] = "transport_error"
    elif isinstance(exc, (ValueError, IndexError, TypeError, KeyError)):
        fields["error_type"] = "protocol_error"
    return fields


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    chunks: List[bytes] = []
    while True:
        size_line = await reader.readline()
        size = int(size_line.split(b";", 1)[0].strip(), 16)
        if not size:
            while (await reader.readline()) not in (b"\r\n", b""):
                pass
            break
        chunks.append(await reader.readexactly(size))
        if await reader.readexactly(2) != b"\r\n":
            raise ValueError("Malformed HTTP chunk delimiter")
    return b"".join(chunks)


async def _iter_body_chunks(reader: asyncio.StreamReader, fields: Dict[str, str]) -> AsyncIterator[bytes]:
    """Yield body bytes as they arrive (chunked, content-length, or until EOF)."""
    if "chunked" in fields.get("transfer-encoding", ""):
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise asyncio.IncompleteReadError(b"", None)
            raw_size = size_line.split(b";", 1)[0].strip()
            size = int(raw_size, 16) if raw_size else 0
            if not size:
                while True:
                    trailer = await reader.readline()
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                return
            yield await reader.readexactly(size)
            if await reader.readexactly(2) != b"\r\n":
                raise ValueError("Malformed HTTP chunk delimiter")
        return
    if "content-length" in fields:
        remaining = int(fields["content-length"])
        while remaining > 0:
            chunk = await reader.read(min(65536, remaining))
            if not chunk:
                raise asyncio.IncompleteReadError(b"", remaining)
            remaining -= len(chunk)
            yield chunk
        return
    while True:
        chunk = await reader.read(65536)
        if not chunk:
            return
        yield chunk


async def post_json(
    host: str,
    port: int,
    path: str,
    payload: Dict[str, Any],
    timeout: float = 240,
) -> Any:
    """Send one HTTP/1.1 JSON POST over raw asyncio streams with bounded timeout."""

    async def exchange() -> Any:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            body = json.dumps(payload).encode()
            headers = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            writer.write(headers + body)
            await writer.drain()

            raw_headers = await reader.readuntil(b"\r\n\r\n")
            lines = raw_headers.decode("latin1").split("\r\n")
            status = int(lines[0].split()[1])
            fields = {
                key.strip().lower(): value.strip().lower()
                for line in lines[1:]
                if ":" in line
                for key, value in [line.split(":", 1)]
            }

            if not 200 <= status < 300:
                raise InferenceHTTPError(status)
            if "chunked" in fields.get("transfer-encoding", ""):
                response = await _read_chunked_body(reader)
            elif "content-length" in fields:
                response = await reader.readexactly(int(fields["content-length"]))
            else:
                response = await reader.read()

            return json.loads(response)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)

    return await asyncio.wait_for(exchange(), timeout=timeout)


async def post_json_stream(
    host: str,
    port: int,
    path: str,
    payload: Dict[str, Any],
    timeout: float = 240,
) -> Tuple[List[Tuple[float, Any]], Optional[Any]]:
    """POST a streaming request and return ``(events, non_stream_json)``.

    Each SSE ``data:`` record is paired with the ``time.perf_counter()`` at which it became
    observable to the client.  A server that ignores ``stream: true`` and answers with one
    ordinary JSON body is returned through ``non_stream_json`` (its timing is still recorded
    as a single event).
    """

    async def exchange() -> Tuple[List[Tuple[float, Any]], Optional[Any]]:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            body = json.dumps(payload).encode()
            headers = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            writer.write(headers + body)
            await writer.drain()

            raw_headers = await reader.readuntil(b"\r\n\r\n")
            lines = raw_headers.decode("latin1").split("\r\n")
            status = int(lines[0].split()[1])
            fields = {
                key.strip().lower(): value.strip().lower()
                for line in lines[1:]
                if ":" in line
                for key, value in [line.split(":", 1)]
            }
            content_type = fields.get("content-type", "")
            is_sse = "text/event-stream" in content_type

            if not 200 <= status < 300:
                raise InferenceHTTPError(status)

            events: List[Tuple[float, Any]] = []
            if is_sse:
                buffer = b""
                async for chunk in _iter_body_chunks(reader, fields):
                    now = time.perf_counter()
                    buffer += chunk
                    while b"\n" in buffer:
                        raw_line, buffer = buffer.split(b"\n", 1)
                        line = raw_line.strip(b"\r")
                        if not line.startswith(b"data:"):
                            continue
                        data = line[len(b"data:"):].strip()
                        if data == b"[DONE]" or not data:
                            continue
                        try:
                            events.append((now, json.loads(data)))
                        except ValueError:
                            # A malformed SSE frame is a protocol error for this request.
                            raise ValueError("Malformed SSE JSON frame")
                return events, None

            raw = b""
            async for chunk in _iter_body_chunks(reader, fields):
                raw += chunk
            now = time.perf_counter()
            parsed = json.loads(raw) if raw else None
            if parsed is not None:
                events.append((now, parsed))
            return events, parsed
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)

    return await asyncio.wait_for(exchange(), timeout=timeout)


def _build_inference_request(
    engine_kind: str,
    model_id: str,
    prompt_ids: Any,
    req_out_len: int,
    *,
    stream: bool = False,
    ignore_eos: bool = True,
    cache_salt: str = "",
) -> Tuple[str, Dict[str, Any]]:
    if engine_kind == "sglang":
        payload: Dict[str, Any] = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": req_out_len,
                "ignore_eos": bool(ignore_eos),
            },
            "return_logprob": False,
        }
        if stream:
            payload["stream"] = True
        if cache_salt:
            # Unique cache namespace without changing any prompt token (design §4.4.6 cache state).
            payload["cache_salt"] = cache_salt
        return "/generate", payload
    payload = {
        "model": model_id,
        "prompt": prompt_ids,
        "max_tokens": req_out_len,
        "temperature": 0.0,
        "ignore_eos": bool(ignore_eos),
    }
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    return "/v1/completions", payload


def _input_digests(inputs: Sequence[Any]) -> Tuple[str, List[str]]:
    """Canonical per-prompt SHA-256 list and its order-bound digest."""
    hashes: List[str] = []
    for item in inputs:
        prompt = item[0] if (isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int)) else item
        hashes.append(hashlib.sha256(
            json.dumps(prompt, separators=(",", ":")).encode("utf-8")
        ).hexdigest())
    order = hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode("utf-8")).hexdigest()
    return order, hashes


def _percentile_nearest_rank(values: Sequence[float], q: float) -> Optional[float]:
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not nums:
        return None
    rank = max(1, int(math.ceil(q * len(nums))))
    return nums[min(len(nums) - 1, rank - 1)]


def _median(values: Sequence[float]) -> Optional[float]:
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not nums:
        return None
    mid = len(nums) // 2
    if len(nums) % 2:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def _analyze_stream_events(
    engine_kind: str,
    events: Sequence[Tuple[float, Any]],
    started: float,
    ended: float,
) -> Dict[str, Any]:
    """Turn observable SSE frames into one request's TTFT / ITL / TPOT evidence.

    Token counts come from the engine's cumulative ``completion_tokens`` (SGLang) or final
    ``usage`` (vLLM).  When a single frame carries several tokens, the intra-frame per-token
    timestamps are unknowable: ITL p99 is left unavailable and avg ITL is the observable
    first→last-token span divided by the reported token count minus one.
    """
    first_token_ts: Optional[float] = None
    last_token_ts: Optional[float] = None
    intervals_ms: List[float] = []
    content_events = 0
    merged_frames = 0
    same_ts_boundaries = 0
    prev_cum = 0
    reported_tokens: Optional[int] = None
    cached_tokens = 0
    cached_tokens_reported = False
    prompt_tokens: Optional[int] = None
    finish_reason = ""
    token_source = ""
    for ts, obj in events:
        if not isinstance(obj, dict):
            continue
        if engine_kind == "sglang":
            meta = obj.get("meta_info") or {}
            cum = int(meta.get("completion_tokens") or 0)
            text = str(obj.get("text") or "")
            if meta.get("cached_tokens") is not None:
                cached_tokens = max(cached_tokens, int(meta.get("cached_tokens") or 0))
                cached_tokens_reported = True
            if meta.get("prompt_tokens") is not None:
                prompt_tokens = int(meta.get("prompt_tokens") or 0)
            if meta.get("finish_reason"):
                finish_reason = str(meta.get("finish_reason"))
            delta = cum - prev_cum
            if delta > 0 or (text and cum == 0 and prev_cum == 0):
                if delta <= 0:
                    delta = 1
                content_events += 1
                if first_token_ts is None:
                    first_token_ts = ts
                if last_token_ts is not None:
                    if ts <= last_token_ts:
                        same_ts_boundaries += 1
                    intervals_ms.append(max(0.0, (ts - last_token_ts) * 1000.0))
                if delta > 1:
                    merged_frames += 1
                last_token_ts = ts
                prev_cum = cum if cum > 0 else prev_cum + 1
                reported_tokens = max(int(reported_tokens or 0), cum or prev_cum)
                token_source = "meta_info.completion_tokens"
        else:
            choices = obj.get("choices") or []
            ch = choices[0] if choices and isinstance(choices[0], dict) else {}
            text = str(ch.get("text") or "")
            if ch.get("finish_reason"):
                finish_reason = str(ch.get("finish_reason"))
            if text:
                content_events += 1
                if first_token_ts is None:
                    first_token_ts = ts
                if last_token_ts is not None:
                    if ts <= last_token_ts:
                        same_ts_boundaries += 1
                    intervals_ms.append(max(0.0, (ts - last_token_ts) * 1000.0))
                last_token_ts = ts
                prev_cum += 1
            usage = obj.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                reported_tokens = int(usage.get("completion_tokens") or 0)
                token_source = "usage.completion_tokens"
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens or 0)
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached_tokens = max(cached_tokens, int(details.get("cached_tokens") or 0))
                    cached_tokens_reported = True

    tokens = reported_tokens if reported_tokens is not None else prev_cum
    if token_source == "" and tokens:
        token_source = "observed_chunks"
    if engine_kind != "sglang" and reported_tokens is not None and reported_tokens > content_events:
        # vLLM gives only final usage counts; fewer content chunks than tokens means merged frames.
        merged_frames = max(merged_frames, reported_tokens - content_events)
    e2e_ms = max(0.0, (ended - started) * 1000.0)
    ttft_ms: Optional[float] = None
    if first_token_ts is not None:
        ttft_ms = max(0.0, (first_token_ts - started) * 1000.0)
    avg_tpot_ms: Optional[float] = None
    avg_itl_ms: Optional[float] = None
    itl_p99_ms: Optional[float] = None
    itl_reason = ""
    if tokens is not None and tokens > 1 and first_token_ts is not None and last_token_ts is not None and last_token_ts > first_token_ts:
        # A single coalesced frame with all tokens gives no non-zero first→last span; leaving
        # TPOT unmeasured is safer than claiming zero (contract metrics must be observable).
        avg_tpot_ms = round(max(0.0, (last_token_ts - first_token_ts)) * 1000.0 / (tokens - 1), 4)
    exact_itl = bool(
        tokens is not None and tokens > 1 and len(intervals_ms) == tokens - 1
        and merged_frames == 0 and same_ts_boundaries == 0
    )
    span_estimate_ms: Optional[float] = None
    if exact_itl:
        avg_itl_ms = round(sum(intervals_ms) / len(intervals_ms), 4)
        itl_p99_ms = round(float(_percentile_nearest_rank(intervals_ms, 0.99) or 0.0), 4)
    else:
        if tokens is not None and tokens > 1 and first_token_ts is not None and last_token_ts is not None:
            span_estimate_ms = round(max(0.0, (last_token_ts - first_token_ts)) * 1000.0 / (tokens - 1), 4)
        if tokens is None or tokens <= 1:
            itl_reason = "fewer than two observed output tokens"
        elif merged_frames:
            itl_reason = (
                f"{merged_frames} merged SSE frame(s) contain multiple tokens; per-token timestamps unavailable"
            )
        elif same_ts_boundaries:
            itl_reason = (
                f"{same_ts_boundaries} token boundary/boundaries share an arrival timestamp (coalesced read); "
                "per-token ITL unavailable"
            )
        else:
            itl_reason = "observable token boundaries do not match reported completion token count"
    # TPOT needs only first-token, last-token and the engine-reported token count; merged
    # mid-stream frames make ITL p99 unavailable but do not invalidate TPOT (design §4.4.5).
    return {
        "tokens": int(tokens or 0),
        "ttft_ms": round(ttft_ms, 4) if ttft_ms is not None else None,
        "e2e_ms": round(e2e_ms, 4),
        "avg_tpot_ms": avg_tpot_ms,
        "tpot_span_estimate_ms": span_estimate_ms,
        "avg_itl_ms": avg_itl_ms,
        "itl_p99_ms": itl_p99_ms,
        "itl_ms": [round(x, 4) for x in intervals_ms] if exact_itl else [],
        "itl_exact": exact_itl,
        "itl_available": bool(exact_itl),
        "itl_reason": itl_reason,
        "content_events": content_events,
        "merged_frames": merged_frames,
        "cached_tokens": int(cached_tokens or 0),
        "cached_tokens_reported": bool(cached_tokens_reported),
        "prompt_tokens": prompt_tokens,
        "finish_reason": finish_reason,
        "token_count_source": token_source,
    }


def summarize_request_samples(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-request streaming evidence into the §4.4.5 measurement fields."""
    ok_rows = [s for s in samples if s.get("ok")]
    def observed(key):
        return [float(row[key]) for row in ok_rows if isinstance(row.get(key), (int, float))
                and math.isfinite(row[key]) and row[key] > 0]
    ttfts = observed("ttft_ms")
    itls = [float(s["avg_itl_ms"]) for s in ok_rows if s.get("avg_itl_ms") is not None]
    tpots = observed("avg_tpot_ms")
    all_intervals = [float(x) for s in ok_rows for x in (s.get("itl_ms") or [])]
    complete = bool(samples) and len(samples) == len(ok_rows) == len(ttfts) == len(tpots)
    missing_reason = "" if complete else "every request must succeed and have measurable TTFT and TPOT"
    if not complete:
        ttfts, tpots = [], []
    p95_ttft, p95_tpot = ttfts, tpots
    return {
        "p50_ttft_ms": round(float(_median(ttfts)), 4) if ttfts else None,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 4) if ttfts else None,
        "p95_ttft_ms": round(float(_percentile_nearest_rank(p95_ttft, 0.95)), 4) if p95_ttft else None,
        "avg_itl_ms": round(sum(itls) / len(itls), 4) if itls else None,
        "itl_p99_ms": round(float(_percentile_nearest_rank(all_intervals, 0.99)), 4) if all_intervals else None,
        "avg_tpot_ms": round(sum(tpots) / len(tpots), 4) if tpots else None,
        "p95_tpot_ms": round(float(_percentile_nearest_rank(p95_tpot, 0.95)), 4) if p95_tpot else None,
        "stream_metrics_available": complete,
        "stream_metrics_reason": missing_reason,
        "itl_available": bool(all_intervals),
        "stream_requests_measured": len(ttfts),
        "cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in ok_rows),
        "send_lag_ms": round(sum(float(s.get("send_lag_ms") or 0.0) for s in ok_rows) / max(1, len(ok_rows)), 4),
        "merged_chunk_requests": sum(1 for s in ok_rows if s.get("merged_frames")),
        "itl_unavailable_requests": sum(1 for s in ok_rows if s.get("itl_p99_ms") is None),
    }


async def run_requests(
    inputs: Sequence[Any],
    concurrency: int,
    output_len: int,
    port: int,
    engine_kind: str,
    model_id: str = "",
    host: str = "127.0.0.1",
    timeout: float = 600,
    *,
    stream: bool = True,
    ignore_eos: bool = True,
) -> Tuple[List[Tuple[int, float, bool]], float, Dict[str, Any]]:
    """Dispatch deterministic fixed-length generation requests under bounded concurrency.

    The return tuple keeps its original ``(tokens, latency_ms, ok)`` rows for callers that only
    rank drain.  Streaming evidence (TTFT/ITL/TPOT and per-request timelines) is attached to
    ``telemetry['request_samples']`` and the aggregate fields in the same dict.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))
    active = 0
    peak = 0
    errors: Counter[str] = collections.Counter()
    request_samples: Dict[int, Dict[str, Any]] = {}
    input_order_digest, input_hashes = _input_digests(inputs)

    async def send_one(index: int, item: Any) -> Tuple[int, float, bool]:
        nonlocal active, peak
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
            prompt_ids, req_out_len = item
        else:
            prompt_ids, req_out_len = item, output_len

        async with semaphore:
            active += 1
            peak = max(peak, active)
            started = time.perf_counter()
            cache_salt = secrets.token_hex(8) if engine_kind == "sglang" else ""
            path, payload = _build_inference_request(
                engine_kind, model_id, prompt_ids, req_out_len, stream=stream,
                ignore_eos=ignore_eos, cache_salt=cache_salt,
            )
            try:
                if stream:
                    events, non_stream = await post_json_stream(host, port, path, payload, timeout=timeout)
                    ended = time.perf_counter()
                    evidence = _analyze_stream_events(engine_kind, events, started, ended)
                    if non_stream is not None:
                        metadata = non_stream.get("meta_info" if engine_kind == "sglang" else "usage") or {}
                        tokens = int(metadata.get("completion_tokens") or evidence.get("tokens") or 0)
                        evidence["tokens"] = tokens
                        evidence["ttft_ms"] = None
                        evidence["avg_tpot_ms"] = None
                        evidence["avg_itl_ms"] = None
                        evidence["itl_p99_ms"] = None
                        evidence["itl_reason"] = "server returned a non-streaming JSON response"
                else:
                    response = await post_json(host, port, path, payload, timeout=timeout)
                    ended = time.perf_counter()
                    metadata = response.get("meta_info" if engine_kind == "sglang" else "usage") or {}
                    tokens = int(metadata.get("completion_tokens") or 0)
                    evidence = {
                        "tokens": tokens,
                        "ttft_ms": None,
                        "e2e_ms": round((ended - started) * 1000.0, 4),
                        "avg_tpot_ms": None,
                        "avg_itl_ms": None,
                        "itl_p99_ms": None,
                        "itl_exact": False,
                        "itl_reason": "non-streaming request",
                        "itl_ms": [],
                        "tpot_span_estimate_ms": None,
                        "cached_tokens": int(metadata.get("cached_tokens") or 0),
                        "cached_tokens_reported": metadata.get("cached_tokens") is not None,
                        "prompt_tokens": metadata.get("prompt_tokens"),
                        "finish_reason": "",
                        "content_events": 0,
                        "merged_frames": 0,
                        "token_count_source": "usage",
                        "sse": False,
                    }
                tokens = int(evidence.get("tokens") or 0)
                ok = tokens == req_out_len
                if not ok:
                    evidence["error_type"] = "incomplete_output"
                    errors["incomplete_output"] += 1
                sample = {
                    "index": index,
                    "ok": ok,
                    "tokens": tokens,
                    "e2e_ms": evidence.get("e2e_ms", (ended - started) * 1000.0),
                    # closed-loop: a slot is taken before the request clock starts
                    "send_lag_ms": 0.0,
                    "queue_wait_ms": 0.0,
                    "cache_salt": cache_salt,
                    "input_sha256": input_hashes[index],
                    **evidence,
                }
                request_samples[index] = sample
                return tokens, sample["e2e_ms"], ok
            except Exception as exc:
                failure = _failure_fields(exc)
                errors[failure["error_type"]] += 1
                e2e = (time.perf_counter() - started) * 1000.0
                request_samples[index] = {
                    "index": index, "ok": False, "tokens": 0, "ttft_ms": None,
                    "e2e_ms": e2e, "avg_tpot_ms": None, "avg_itl_ms": None,
                    "itl_p99_ms": None, **failure,
                    "send_lag_ms": 0.0, "queue_wait_ms": 0.0,
                    "cache_salt": cache_salt, "input_sha256": input_hashes[index],
                }
                return 0, e2e, False
            finally:
                active -= 1

    started = time.perf_counter()
    rows = await asyncio.gather(*(send_one(i, item) for i, item in enumerate(inputs)))
    elapsed = max(0.001, time.perf_counter() - started)
    samples = [request_samples[i] for i in range(len(inputs)) if i in request_samples]
    summary = summarize_request_samples(samples)
    telemetry = {
        "client": "asyncio_http1",
        "peak_inflight": peak,
        "dispatched_requests": len(inputs),
        "error_types": dict(errors),
        "concurrency_limit": concurrency,
        "stream": bool(stream),
        "request_samples": samples,
        "input_order_digest": input_order_digest,
        "input_sha256": input_hashes,
        "cache_salts": [smp.get("cache_salt") for smp in samples],
        **summary,
    }
    return list(rows), elapsed, telemetry


async def run_open_loop_requests(
    inputs: Sequence[Any],
    request_rate: float,
    port: int,
    engine_kind: str,
    model_id: str = "",
    host: str = "127.0.0.1",
    timeout: float = 600,
    *,
    output_len: int = 0,
    ignore_eos: bool = True,
    lead_in_sec: float = 0.05,
) -> Dict[str, Any]:
    """Fixed-rate, pre-scheduled open arrival (红藤 3.0 §3.5).

    Every request has a plan timestamp *before* dispatch; a request never waits for a previous
    request to finish before its own clock starts.  TTFT is measured from the planned arrival
    time, so client emission lag and server queueing are both included (never silently dropped).
    The returned dictionary also estimates the in-window queue-growth slope (requests/s) so a
    latency-passing but steadily backlogged point cannot be called sustainable.
    """
    if request_rate <= 0:
        raise ValueError("request_rate must be positive")
    count = len(inputs)
    spacing = 1.0 / float(request_rate)
    samples: List[Optional[Dict[str, Any]]] = [None] * count
    completions: List[float] = []
    plan_times: List[float] = []
    input_order_digest, input_hashes = _input_digests(inputs)

    async def _send(index: int, item: Any, plan_ts: float) -> None:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
            prompt_ids, req_out_len = item
        else:
            prompt_ids, req_out_len = item, output_len
        send_ts = time.perf_counter()
        send_lag_ms = max(0.0, (send_ts - plan_ts) * 1000.0)
        cache_salt = secrets.token_hex(8) if engine_kind == "sglang" else ""
        path, payload = _build_inference_request(
            engine_kind, model_id, prompt_ids, req_out_len, stream=True,
            ignore_eos=ignore_eos, cache_salt=cache_salt,
        )
        try:
            events, non_stream = await post_json_stream(host, port, path, payload, timeout=timeout)
            ended = time.perf_counter()
            # TTFT uses the plan timestamp as time zero (includes lag and queueing).
            evidence = _analyze_stream_events(engine_kind, events, plan_ts, ended)
            if non_stream is not None:
                metadata = non_stream.get("meta_info" if engine_kind == "sglang" else "usage") or {}
                tokens = int(metadata.get("completion_tokens") or 0)
                evidence.update(tokens=tokens, ttft_ms=None, avg_tpot_ms=None,
                                avg_itl_ms=None, itl_p99_ms=None, itl_ms=[], itl_exact=False,
                                itl_reason="server returned a non-streaming JSON response")
            tokens = int(evidence.get("tokens") or 0)
            ok = tokens == req_out_len
            if not ok:
                evidence["error_type"] = "incomplete_output"
            samples[index] = {
                "index": index, "ok": ok, "tokens": tokens,
                "plan_ts": plan_ts, "send_ts": send_ts, "end_ts": ended,
                "send_lag_ms": round(send_lag_ms, 4),
                "queue_wait_ms": round(send_lag_ms, 4),
                "e2e_from_send_ms": round((ended - send_ts) * 1000.0, 4),
                "cache_salt": cache_salt,
                "input_sha256": input_hashes[index],
                **evidence,
            }
            completions.append(ended)
        except Exception as exc:
            ended = time.perf_counter()
            samples[index] = {
                "index": index, "ok": False, "tokens": 0, "ttft_ms": None,
                "e2e_ms": round((ended - plan_ts) * 1000.0, 4), "avg_tpot_ms": None,
                "avg_itl_ms": None, "itl_p99_ms": None, "itl_ms": [],
                "send_lag_ms": round(send_lag_ms, 4), "queue_wait_ms": round(send_lag_ms, 4),
                **_failure_fields(exc), "plan_ts": plan_ts,
                "send_ts": send_ts, "end_ts": ended,
                "cache_salt": cache_salt,
                "input_sha256": input_hashes[index],
            }
            completions.append(ended)

    base_ts = time.perf_counter() + max(0.0, lead_in_sec)
    dispatcher = asyncio.create_task(_dispatch_open_loop(inputs, base_ts, spacing, plan_times, _send))
    await dispatcher
    # The dispatcher has already joined all tasks. A dropped sample must reach
    # the evidence check rather than waiting forever for an impossible completion.
    all_samples = [s for s in samples if s is not None]
    drain_end = max(completions) if completions else base_ts
    elapsed = max(1e-6, drain_end - base_ts)
    summary = summarize_request_samples(all_samples)
    ok_rows = [s for s in all_samples if s.get("ok")]
    tot_out = sum(int(s.get("tokens") or 0) for s in all_samples)
    errors = count - len(ok_rows)
    error_types: Counter[str] = collections.Counter()
    for s in all_samples:
        if not s.get("ok"):
            error_types[s["error_type"]] += 1

    def _pct(values_: List[float], q: float) -> Optional[float]:
        if not values_:
            return None
        return round(float(_percentile_nearest_rank(values_, q)), 4)

    send_lags = [float(s.get("send_lag_ms") or 0.0) for s in all_samples]
    # Time series of outstanding requests: arrivals at plan time, departures at completion.
    queue_samples: List[Dict[str, Any]] = []
    if count:
        sorted_plans = sorted(plan_times)
        sorted_done = sorted(completions)
        steps = 40
        for i in range(steps + 1):
            t = base_ts + elapsed * i / steps
            arrived = bisect.bisect_right(sorted_plans, t)
            finished = bisect.bisect_right(sorted_done, t)
            queue_samples.append({"t_s": round(t - base_ts, 3), "outstanding": max(0, arrived - finished)})
    growth_rps: Optional[float] = None
    if len(queue_samples) >= 4:
        tail = queue_samples[len(queue_samples) // 2:]
        xs = [q["t_s"] for q in tail]
        ys = [float(q["outstanding"]) for q in tail]
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        denom = sum((x - x_mean) ** 2 for x in xs)
        if denom > 0:
            growth_rps = round(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom, 6)

    result: Dict[str, Any] = {
        "latency_ms": round(elapsed * 1000.0, 2),
        "elapsed_s": elapsed,
        "drain_sec": round(elapsed, 3),
        "qps": round(len(ok_rows) / elapsed, 4),
        "output_tok_s": round(tot_out / elapsed, 3),
        "errors": errors,
        "error_rate": errors / max(1, count),
        "requests": count,
        "request_rate": float(request_rate),
        "offered_qps": float(request_rate),
        "plan_count": len(plan_times),
        "send_lag_ms": round(sum(send_lags) / max(1, len(send_lags)), 4),
        "send_lag_p95_ms": _pct(send_lags, 0.95),
        "queue_growth_rps": growth_rps,
        "queue_samples": queue_samples[:24],
        "error_types": dict(error_types),
        "request_samples": all_samples,
        "input_order_digest": input_order_digest,
        "input_sha256": input_hashes,
        "cache_salts": [smp.get("cache_salt") for smp in all_samples],
        "stream_metrics_available": bool(summary.get("stream_metrics_available")),
        "stream_metrics_reason": summary.get("stream_metrics_reason", ""),
        **summary,
    }
    try:
        from redrsi_serve.run_spec import compute_tier_goodput
        # tier goodput needs the contract; the caller can attach it via slo_targets.
    except Exception:
        pass
    return result


async def _dispatch_open_loop(inputs: Sequence[Any], base_ts: float, spacing: float,
                              plan_times: List[float], send) -> None:
    """Emit requests at their precomputed plan timestamps without awaiting completion."""
    tasks: List[asyncio.Task] = []
    for index, item in enumerate(inputs):
        plan_ts = base_ts + index * spacing
        plan_times.append(plan_ts)
        delay = plan_ts - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(send(index, item, plan_ts)))
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
