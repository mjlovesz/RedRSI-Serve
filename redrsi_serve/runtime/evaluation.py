"""Deterministic Golden Numerical Fidelity Verification and Throughput Benchmarking."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.async_benchmark import run_requests
from redrsi_serve.board import (
    CudaExtensionSpec,
    PatchRequest,
    compute_roofline_bounds,
    introspect_model_and_engine,
)
from redrsi_serve.diagnostics import summarize_log
from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    classify_engine_modification,
    patch_sglang_source_for_hot_reload,
)
from redrsi_serve.measurement import require_complete_measurement
from redrsi_serve.native_environment import merge_paths, native_environment
from redrsi_serve.process_ownership import owned_processes, terminate_owned
from redrsi_serve.profile_trace import export_ascend_traces, hardware_hotspots
from redrsi_serve.public_accuracy import (
    GSM8K_MAX_DROP_PCT,
    GSM8K_MAX_NEW_TOKENS,
    compare_public_accuracy,
    evaluate_gsm8k,
    load_gsm8k_dataset,
)
from redrsi_serve.reference_pack import load_pack, save_pack
from redrsi_serve.runtime.hardware import (
    _ADMIN_KEY,
    _DECODE_ONLY_KEYS,
    _NO_PROXY_OPENER,
    _PREFILL_ONLY_KEYS,
    HOT_GRAPH_SCHED_KEYS,
    HOT_SCHED_KEYS,
    _cuda_compat_needed,
    _detect_local_ip,
    _detect_rdma_ib_devices,
    _find_cuda_compat,
    _http_json,
    _http_json_url,
    _resolve_engine_hook,
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.source_control import clone_independent
from redrsi_serve.workload_observation import observe_worker_logs


class EngineEvaluationMixin:
    """Implements two-level lossless golden verification (Δp) and fixed-workload throughput sweeps."""


    def _infer_one(
        self,
        *,
        input_ids: Optional[List[int]] = None,
        text: Optional[str] = None,
        max_new_tokens: int = 32,
        return_logprob: bool = False,
        logprob_start_len: Optional[int] = None,
        timeout: float = 120.0,
        ignore_eos: bool = True,
    ) -> Dict[str, Any]:
        if self.engine_kind == "sglang":
            payload: Dict[str, Any] = {
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": ignore_eos,
                },
                "return_logprob": return_logprob,
            }
            if input_ids is not None:
                payload["input_ids"] = input_ids
            elif text is not None:
                payload["text"] = text
            if logprob_start_len is not None:
                payload["logprob_start_len"] = logprob_start_len
            resp = _resolve_engine_hook('_http_json', _http_json)(self.port, "/generate", payload, timeout=timeout)
            meta = resp.get("meta_info") or {}
            out_lps = meta.get("output_token_logprobs") or []
            in_lps = meta.get("input_token_logprobs") or []
            tok_ids = [int(x[1]) for x in out_lps if isinstance(x, (list, tuple)) and len(x) >= 2 and x[1] is not None]
            lp_vals = [float(x[0]) for x in out_lps if isinstance(x, (list, tuple)) and x[0] is not None]
            in_tok_ids = [int(x[1]) for x in in_lps if isinstance(x, (list, tuple)) and len(x) >= 2 and x[1] is not None]
            in_lp_vals = [float(x[0]) for x in in_lps if isinstance(x, (list, tuple)) and x[0] is not None]
            comp_cnt = int(meta.get("completion_tokens") or len(tok_ids))
            return {
                "text": str(resp.get("text") or ""),
                "output_ids": tok_ids,
                "output_logprobs": lp_vals,
                "input_ids": in_tok_ids,
                "input_logprobs": in_lp_vals,
                "completion_tokens": comp_cnt,
            }

        model_id = str(self.launch_cfg.get("served_model_name") or self.launch_cfg.get("model") or self.model_path)
        oai_payload: Dict[str, Any] = {
            "model": model_id,
            "prompt": input_ids if input_ids is not None else (text or ""),
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "ignore_eos": ignore_eos,
        }
        if return_logprob:
            oai_payload["logprobs"] = 1
            oai_payload["return_tokens_as_token_ids"] = True
        if logprob_start_len is not None:
            oai_payload["echo"] = True
        resp = _resolve_engine_hook('_http_json', _http_json)(self.port, "/v1/completions", oai_payload, timeout=timeout)
        ch0 = ((resp.get("choices") or [{}])[0]) or {}
        lp_obj = ch0.get("logprobs") or {}
        raw_toks = lp_obj.get("tokens") or []
        raw_lps = lp_obj.get("token_logprobs") or []
        usage = resp.get("usage") or {}
        comp_cnt = int(usage.get("completion_tokens") or 0)

        def _parse_tok_id(t: Any) -> int:
            if isinstance(t, int):
                return t
            m = re.search(r"token_id:(\d+)", str(t))
            if not m:
                raise ValueError("Completion server did not return real token IDs; teacher-forced validation cannot use hashes of token text")
            return int(m.group(1))

        if logprob_start_len is not None and raw_lps:
            prompt_count = int(usage.get("prompt_tokens") or 0)
            if prompt_count <= 0 or len(raw_toks) < prompt_count:
                raise ValueError("Echo logprobs lack a valid prompt boundary")
            return {
                "text": str(ch0.get("text") or ""),
                "output_ids": [_parse_tok_id(t) for t in raw_toks[prompt_count:]],
                "output_logprobs": [float(x) for x in raw_lps[prompt_count:] if x is not None],
                "input_ids": [_parse_tok_id(t) for t in raw_toks[:prompt_count]],
                "input_logprobs": [float(x) for x in raw_lps[1:prompt_count] if x is not None],
                "completion_tokens": comp_cnt,
            }
        out_ids = [_parse_tok_id(t) for t in raw_toks]
        return {
            "text": str(ch0.get("text") or ""),
            "output_ids": out_ids,
            "output_logprobs": [float(x) for x in raw_lps if x is not None],
            "input_ids": [],
            "input_logprobs": [],
            "completion_tokens": comp_cnt or len(out_ids),
        }

    # ------------------------------------------------- Golden, FastProbe & Full Speed

    def _build_deterministic_inputs(self) -> None:
        cfg_file = self.model_path / "config.json"
        vocab_hi = 16000
        if cfg_file.is_file():
            with contextlib.suppress(Exception):
                c = json.loads(cfg_file.read_text(encoding="utf-8"))
                tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else c
                vsz = int(tc.get("vocab_size") or c.get("vocab_size") or 32000)
                vocab_hi = max(2000, min(18000, vsz - 256))

        rng = random.Random(20261205)

        def _seq(length: int) -> List[int]:
            return [rng.randint(512, vocab_hi) for _ in range(length)]

        shared_doc = (
            "System Architecture Context:\n"
            + ("In modern distributed LLM serving, Tensor Parallelism, Expert Parallelism, "
               "paged KV-cache management, and static graph replay cooperate to minimize TTFT and TPOT. " * 10)
        )
        # 6 fast natural-language/code/math Golden prompts (`max_new_tokens=32` -> ~1.5s parallel check!)
        self._golden_natural_texts: List[Tuple[str, int]] = [
            ("请简要推导注意力机制中 Softmax 缩放因子 1/sqrt(d_k) 的方差稳定性证明：", 32),
            ("Write a clean, iterative Python function `merge_intervals(intervals)` in O(N log N) time:\n```python\n", 32),
            ("在大规模 MoE 推理引擎中，对比 Tensor Parallelism 与 Expert Parallelism 在通信量与显存占用上的核心权衡：", 32),
            ("Solve step by step: If f(x) = 3x^3 - 5x^2 + 2x - 7, compute f'(2) and f''(2). Solution:\n", 32),
            (shared_doc + "\nQuestion: Summarize why chunked prefill prevents decode latency spikes:\n", 32),
            ("解释一下为什么 BF16 浮点数在矩阵乘分块规约顺序改变时会出现微小尾数差：", 32),
        ]
        self.golden_acc_inputs = [(_seq(256), 32) for _ in range(6)]

        # 16-request short diagnostic probe. Its workload differs from the full benchmark.
        probe_buckets = (512, 1024, 1536, 2048)
        self.golden_probe_inputs = [_seq(probe_buckets[i % 4]) for i in range(16)]

        if self.shared_prefix_tokens > 0:
            pref_len = min(self.shared_prefix_tokens, max(128, self.speed_input_len - 128))
            suf_len = max(64, self.speed_input_len - pref_len)
            shared_pref = _seq(pref_len)
            self.golden_speed_inputs = [
                (shared_pref + _seq(suf_len + (i % 7) * 8)[-(suf_len):]) if (i % 10) < 6 else _seq(self.speed_input_len)
                for i in range(self.speed_requests)
            ]
        elif self.input_len_buckets:
            self.golden_speed_inputs = [_seq(self.input_len_buckets[i % len(self.input_len_buckets)]) for i in range(self.speed_requests)]
        elif (self.workload_mode == "offline" and self.speed_input_len in (3840, 4096)
              and not getattr(self, "run_spec", None)):
            bucket_lens = (512, 1024, 2048, 4096, 8192)
            self.golden_speed_inputs = [_seq(bucket_lens[i % len(bucket_lens)]) for i in range(self.speed_requests)]
        elif self.speed_input_len == 3840 and not getattr(self, "run_spec", None):
            bucket_lens = (1024, 2048, 3072, 9216)
            self.golden_speed_inputs = [_seq(bucket_lens[i % 4]) for i in range(self.speed_requests)]
        else:
            self.golden_speed_inputs = [_seq(self.speed_input_len) for i in range(self.speed_requests)]
        self.total_prefill_tokens = sum(len(x) for x in self.golden_speed_inputs)

    def _tokenize_golden_texts_via_server(self) -> None:
        # 1. Fast & clean local `AutoTokenizer` encoding (works for tiktoken, SentencePiece & BPE without partial-UTF8 byte splits!)
        tok_script = (
            "import json, sys\n"
            "from transformers import AutoTokenizer\n"
            f"tok = AutoTokenizer.from_pretrained({str(self.model_path)!r}, trust_remote_code=True)\n"
            "texts = json.loads(sys.stdin.read())\n"
            "print(json.dumps([tok.encode(t, add_special_tokens=False) for t in texts]))\n"
        )
        try:
            r = subprocess.run(
                [self.python_bin, "-c", tok_script],
                input=json.dumps([t for t, _ in self._golden_natural_texts]),
                env=self.build_env(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            out_lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("[")]
            if out_lines:
                enc_list = json.loads(out_lines[-1])
                valid = [(ids[:1024], mx) for ids, (_, mx) in zip(enc_list, self._golden_natural_texts) if len(ids) >= 6]
                if len(valid) >= 4:
                    self.golden_acc_inputs = valid
                    # Also build clean UTF-8 safe probe/speed token sequences by repeating real tokenized corpus!
                    base_corpus: List[int] = []
                    for ids, _ in valid:
                        base_corpus.extend(ids)
                    if len(base_corpus) >= 64:
                        def _real_seq(target_len: int, offset: int) -> List[int]:
                            repeats = (target_len // len(base_corpus)) + 2
                            buf = (base_corpus * repeats)
                            st = (offset * 37) % len(base_corpus)
                            return buf[st : st + target_len]
                        probe_buckets = (512, 1024, 1536, 2048)
                        self.golden_probe_inputs = [_real_seq(probe_buckets[i % 4], i) for i in range(16)]
                        if self.shared_prefix_tokens > 0:
                            pref_len = min(self.shared_prefix_tokens, max(128, self.speed_input_len - 128))
                            suf_len = max(64, self.speed_input_len - pref_len)
                            shared_pref = _real_seq(pref_len, 0)
                            self.golden_speed_inputs = [
                                (shared_pref + _real_seq(suf_len, i + 1)) if (i % 10) < 6 else _real_seq(self.speed_input_len, i + 100)
                                for i in range(self.speed_requests)
                            ]
                        elif self.input_len_buckets:
                            self.golden_speed_inputs = [
                                _real_seq(self.input_len_buckets[i % len(self.input_len_buckets)], i)
                                for i in range(self.speed_requests)
                            ]
                        elif (self.workload_mode == "offline" and self.speed_input_len in (3840, 4096)
                              and not getattr(self, "run_spec", None)):
                            bucket_lens = (512, 1024, 2048, 4096, 8192)
                            self.golden_speed_inputs = [_real_seq(bucket_lens[i % len(bucket_lens)], i) for i in range(self.speed_requests)]
                        elif self.speed_input_len == 3840 and not getattr(self, "run_spec", None):
                            bucket_lens = (1024, 2048, 3072, 9216)
                            self.golden_speed_inputs = [_real_seq(bucket_lens[i % 4], i) for i in range(self.speed_requests)]
                        else:
                            self.golden_speed_inputs = [_real_seq(self.speed_input_len, i) for i in range(self.speed_requests)]
                        self.total_prefill_tokens = sum(len(x) for x in self.golden_speed_inputs)
                    return
        except Exception:
            pass

        # 2. Fallback: Server-side `/generate` tokenization via unified gateway `self.port`
        tokenized: List[Tuple[List[int], int]] = []
        for txt, max_new in self._golden_natural_texts:
            try:
                res = self._infer_one(text=txt, max_new_tokens=1, return_logprob=True, logprob_start_len=0, timeout=60.0)
                ids = res["input_ids"]
                if len(ids) >= 8:
                    tokenized.append((ids[:1024], max_new))
            except Exception:
                continue
        if len(tokenized) >= 4:
            self.golden_acc_inputs = tokenized

    def _query_teacher_forced_logprobs(self, concurrency: int = 1) -> Optional[List[List[float]]]:
        self._flush_cache()

        def _one_tf(pair: Tuple[Tuple[List[int], int], List[int]]) -> Optional[List[float]]:
            (inp_ids, max_new), ref_toks = pair
            try:
                res = self._infer_one(
                    input_ids=inp_ids + ref_toks,
                    max_new_tokens=1,
                    return_logprob=True,
                    logprob_start_len=max(0, len(inp_ids) - 1),
                    timeout=90.0,
                )
            except Exception:
                return None
            vals = res["input_logprobs"]
            return vals[-max_new:] if len(vals) >= max_new else None

        if concurrency <= 1:
            rows = [_one_tf(p) for p in zip(self.golden_acc_inputs, self.golden_acc_tokens)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(_one_tf, zip(self.golden_acc_inputs, self.golden_acc_tokens)))
        if any(r is None for r in rows):
            return None
        return [r for r in rows if r is not None]

    @staticmethod
    def _compute_tf_divergence(cand_tf: List[List[float]], ref_tf: List[List[float]]) -> Tuple[float, float, float]:
        if not ref_tf or len(cand_tf) != len(ref_tf) or any(len(c) != len(r) or not r for c, r in zip(cand_tf, ref_tf)):
            raise ValueError('Teacher-forced comparison requires every reference position')
        if any(not math.isfinite(v) for rows in (cand_tf, ref_tf) for row in rows for v in row):
            raise ValueError('Teacher-forced logprobs contain NaN/Inf')
        prob_diffs: List[float] = []
        w_kl_terms: List[float] = []
        for c_seq, r_seq in zip(cand_tf, ref_tf):
            for c_lp, r_lp in zip(c_seq, r_seq):
                p_ref = math.exp(max(-30.0, min(0.0, r_lp)))
                p_cand = math.exp(max(-30.0, min(0.0, c_lp)))
                prob_diffs.append(abs(p_ref - p_cand))
                w_kl_terms.append(p_ref * abs(r_lp - c_lp))
        if not prob_diffs:
            return 0.0, 0.0, 0.0
        prob_diffs.sort()
        mean_p = sum(prob_diffs) / len(prob_diffs)
        p95_p = prob_diffs[min(len(prob_diffs) - 1, int(len(prob_diffs) * 0.95))]
        mean_kl = sum(w_kl_terms) / len(w_kl_terms)
        return mean_p, p95_p, mean_kl

    def _lock_verified_golden_reference(self) -> None:
        if self.reference_pack:
            self.reference_pack_sha256 = load_pack(self, self.reference_pack)
            ok, reason, _, _ = self._run_golden_accuracy(record_reference=False, allow_bf16_ulp=True)
            (self.run_dir / 'reference_validation.json').write_text(json.dumps({
                'ts': time.time(), 'passed': bool(ok), 'reason': reason,
                'reference_pack_sha256': self.reference_pack_sha256,
                'scope': 'frozen numerical screen; not end-task qualification'}, indent=2))
            if not ok:
                raise RuntimeError(f"Frozen numerical reference failed; no recalibration allowed: {reason}")
            return
        self._tokenize_golden_texts_via_server()
        ok1, msg1, tok1, bytes1 = self._run_golden_accuracy(record_reference=True)
        if not ok1:
            raise RuntimeError(f"Failed initial Golden pass 1: {msg1}")
        ok2, msg2, tok2, bytes2 = self._run_golden_accuracy(record_reference=True)
        if not ok2:
            raise RuntimeError(f"Failed initial Golden pass 2: {msg2}")
        if bytes1 != bytes2 or tok1 != tok2:
            stable_inputs = [inp for inp, t1, t2 in zip(self.golden_acc_inputs, tok1, tok2) if t1 == t2]
            if len(stable_inputs) >= 3:
                self.golden_acc_inputs = stable_inputs
                ok3, _, tok1, bytes1 = self._run_golden_accuracy(record_reference=True)
                if not ok3:
                    raise RuntimeError("Failed re-locking filtered Golden prompts")
        self.golden_acc_tokens = tok1
        self.golden_acc_bytes = bytes1
        # Self-calibrate intrinsic numerical floor across batch-1 vs batch-6 (supports MXFP4/FP8/BF16 & 1P1D cleanly!)
        tf_ref = self._query_teacher_forced_logprobs(concurrency=1)
        if tf_ref is not None:
            self.golden_tf_lps = tf_ref
            tf_cal = self._query_teacher_forced_logprobs(concurrency=6)
            if tf_cal is not None:
                cal_m, cal_p95, cal_kl = self._compute_tf_divergence(tf_cal, tf_ref)
                self.tol_mean_p_diff = round(max(0.025, cal_m * 2.5 + 0.010), 4)
                self.tol_p95_p_diff = round(max(0.095, cal_p95 * 2.5 + 0.025), 4)
                self.tol_w_kl = round(max(0.025, cal_kl * 2.5 + 0.010), 4)
        self.reference_pack_sha256 = save_pack(self, self.run_dir / "reference_pack.json")

    def _lock_public_accuracy_reference(self) -> None:
        """Evaluate the optional public-set baseline once per run.

        This is deliberately separate from the golden reference pack: it is
        only consulted after a borderline numerical golden-gate failure.
        """
        configured = str(getattr(self, "public_accuracy_dataset", "") or "").strip()
        run_dir = getattr(self, "run_dir", None)
        if run_dir is None:
            return
        ref_path = pathlib.Path(run_dir) / "public_accuracy_reference.json"
        if not configured and not ref_path.is_file():
            return
        if ref_path.is_file():
            document = json.loads(ref_path.read_text(encoding="utf-8"))
            meta = document.get("dataset") or {}
            dataset = load_gsm8k_dataset(
                meta.get("path") or "", offset=int(meta.get("offset") or 0),
                limit=int(meta.get("limit") or 0),
            )
            if dataset["sha256"] != meta.get("sha256"):
                raise ValueError("public accuracy reference dataset hash changed")
            self.public_accuracy_reference = document
            return

        limit = int(getattr(self, "public_accuracy_limit", 200))
        max_drop = float(getattr(self, "public_accuracy_max_drop_pct", GSM8K_MAX_DROP_PCT))
        if limit < 0:
            raise ValueError("public_accuracy_limit must be >= 0")
        if max_drop < 0 or max_drop > 100:
            raise ValueError("public_accuracy_max_drop_pct must be between 0 and 100")
        dataset = load_gsm8k_dataset(configured, limit=limit)
        self._flush_cache()
        started = time.monotonic()
        concurrency = min(8, max(1, int(getattr(self, "speed_concurrency", 1))))
        evaluation = evaluate_gsm8k(
            dataset,
            lambda prompt: self._infer_one(
                text=prompt, max_new_tokens=GSM8K_MAX_NEW_TOKENS,
                timeout=180.0, ignore_eos=False,
            )["text"],
            max_new_tokens=GSM8K_MAX_NEW_TOKENS,
            concurrency=concurrency,
        )
        if evaluation["errors"]:
            raise RuntimeError(
                f"Public accuracy baseline had {evaluation['errors']} inference errors"
            )
        document = {
            "schema_version": 1,
            "kind": "public_accuracy_reference",
            "scope": "public task-accuracy fallback baseline; not the golden numerical screen",
            "dataset": {
                "dataset_id": dataset["dataset_id"],
                "source_commit": dataset["source_commit"],
                "sha256": dataset["sha256"],
                "path": dataset["path"],
                "total_rows": dataset["total_rows"],
                "offset": dataset["offset"],
                "limit": dataset["limit"],
                "selected_count": dataset["selected_count"],
            },
            "baseline": evaluation,
            "max_new_tokens": GSM8K_MAX_NEW_TOKENS,
            "max_drop_pct": max_drop,
            "recorded_at": round(time.time(), 3),
            "elapsed_sec": round(time.monotonic() - started, 3),
        }
        tmp = ref_path.with_name(ref_path.name + ".tmp")
        tmp.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ref_path)
        self.public_accuracy_reference = document

    def _run_public_accuracy_fallback(self, golden_reason: str) -> Dict[str, Any]:
        """Check a borderline golden failure against the frozen public-set baseline."""
        reference = getattr(self, "public_accuracy_reference", None)
        if not reference:
            return {
                "status": "unavailable", "passed": False,
                "reason": "public accuracy dataset/reference not configured",
            }
        try:
            meta = reference.get("dataset") or {}
            dataset = load_gsm8k_dataset(
                meta.get("path") or "", offset=int(meta.get("offset") or 0),
                limit=int(meta.get("limit") or 0),
            )
            if dataset["sha256"] != meta.get("sha256"):
                raise ValueError("public accuracy dataset hash changed")
            self._flush_cache()
            started = time.monotonic()
            concurrency = min(8, max(1, int(getattr(self, "speed_concurrency", 1))))
            candidate = evaluate_gsm8k(
                dataset,
                lambda prompt: self._infer_one(
                    text=prompt, max_new_tokens=GSM8K_MAX_NEW_TOKENS,
                    timeout=180.0, ignore_eos=False,
                )["text"],
                max_new_tokens=GSM8K_MAX_NEW_TOKENS,
                concurrency=concurrency,
            )
            comparison = compare_public_accuracy(
                reference["baseline"], candidate,
                max_drop_pct=float(reference.get("max_drop_pct") or GSM8K_MAX_DROP_PCT),
            )
            result: Dict[str, Any] = {
                "status": "passed" if comparison["passed"] else "failed",
                "passed": bool(comparison["passed"]),
                "golden_failure": golden_reason,
                "dataset_id": dataset["dataset_id"],
                "dataset_sha256": dataset["sha256"],
                "selected_count": dataset["selected_count"],
                "baseline": {
                    "correct": reference["baseline"]["correct"],
                    "total": reference["baseline"]["total"],
                    "accuracy": reference["baseline"].get("accuracy"),
                },
                "candidate": {
                    "correct": candidate["correct"],
                    "total": candidate["total"],
                    "accuracy": candidate.get("accuracy"),
                    "errors": candidate["errors"],
                },
                "comparison": comparison,
                "elapsed_sec": round(time.monotonic() - started, 3),
            }
            return result
        except Exception as exc:
            return {
                "status": "error", "passed": False,
                "golden_failure": golden_reason,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _flush_cache(self) -> None:
        if self.engine_kind=='vllm' and self._vllm_control_enabled:
            results=self._vllm_control('flush_cache').get('results') or []
            if not results or not all(result is True for result in results):
                raise RuntimeError('Not every vLLM engine acknowledged prefix-cache reset')
            return
        if self.engine_kind == "vllm":
            if self.strict_measurement:
                result = _resolve_engine_hook('_http_json', _http_json)(self.port, "/reset_prefix_cache", {}, timeout=15.0, admin=True)
                if result is False or (isinstance(result, dict) and (result.get("success") is False or result.get("ok") is False)):
                    raise RuntimeError(f"vLLM native /reset_prefix_cache not acknowledged on 127.0.0.1:{self.port}")
            else:
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/reset_prefix_cache", {}, timeout=8.0, admin=True)
            return
        if self.engine_kind != "sglang":
            return
        if self.strict_measurement:
            targets = [(self.prefill_port, "127.0.0.1"), (self.decode_port, self.decode_host)] if self.decode_host else [(self.port, "127.0.0.1")]
            for port, host in targets:
                result = _resolve_engine_hook('_http_json', _http_json)(port, "/flush_cache", {}, timeout=15.0, admin=True, host=host)
                if result is False or (isinstance(result, dict) and (result.get("success") is False or result.get("ok") is False)):
                    raise RuntimeError(f"Cache reset not acknowledged on {host}:{port}")
            return
        if self.decode_host:
            with contextlib.suppress(Exception):
                _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/flush_cache", {}, timeout=8.0, admin=True, host="127.0.0.1")
            with contextlib.suppress(Exception):
                _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/flush_cache", {}, timeout=8.0, admin=True, host=self.decode_host)
        else:
            with contextlib.suppress(Exception):
                _resolve_engine_hook('_http_json', _http_json)(self.port, "/flush_cache", {}, timeout=8.0, admin=True)

    def _run_golden_accuracy(
        self,
        record_reference: bool = False,
        allow_bf16_ulp: bool = True,
    ) -> Tuple[bool, str, List[List[int]], bytes]:
        self._flush_cache()

        def _eval_idx(item: Tuple[int, Tuple[List[int], int]]) -> Tuple[int, Optional[str], List[int], float, bytes]:
            idx, (inp_ids, max_new) = item
            try:
                res = self._infer_one(input_ids=inp_ids, max_new_tokens=max_new, return_logprob=True, timeout=90.0)
            except Exception as exc:
                return idx, f"Golden #{idx} HTTP error: {exc}", [], 0.0, b""
            tok_ids = res["output_ids"]
            lp_vals = res["output_logprobs"]
            txt = res["text"]
            if len(tok_ids) != max_new:
                return idx, f"Golden #{idx} length mismatch ({len(tok_ids)} != {max_new})", [], 0.0, b""
            if "\x00" in txt or txt.count("\ufffd") > 4:
                return idx, f"Golden #{idx} UTF-8 byte corruption", [], 0.0, b""
            if any((v != v or abs(v) > 1e4) for v in lp_vals):
                return idx, f"Golden #{idx} NaN/Inf detected in logprobs", [], 0.0, b""
            if not record_reference and idx < len(self.golden_acc_tokens):
                if len(set(self.golden_acc_tokens[idx])) >= 6 and len(set(tok_ids)) < 3:
                    return idx, f"Golden #{idx} repetition collapse detected", [], 0.0, b""
            b_chunk = txt.encode("utf-8") + b"|" + ",".join(map(str, tok_ids)).encode("ascii")
            return idx, None, tok_ids, (float(lp_vals[0]) if lp_vals else 0.0), b_chunk

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = sorted(pool.map(_eval_idx, enumerate(self.golden_acc_inputs)), key=lambda x: x[0])

        all_tokens: List[List[int]] = []
        first_lps: List[float] = []
        byte_chunks: List[bytes] = []
        for _, err, tids, lp0, b_chunk in results:
            if err is not None:
                return False, err, [], b""
            all_tokens.append(tids)
            first_lps.append(lp0)
            byte_chunks.append(b_chunk)

        def _finalize_acc(ok_flag: bool, reason_str: str) -> Tuple[bool, str, List[List[int]], bytes]:
            if not ok_flag or getattr(self, "agent_session_suite", None) is None:
                return ok_flag, reason_str, all_tokens, packed_bytes
            model_id = str(self.launch_cfg.get("served_model_name") or self.launch_cfg.get("model") or self.model_path)
            mm_ok, mm_reason = self.agent_session_suite.verify_multiturn_multimodal_golden(
                port=self.port,
                model_id=model_id,
                record_reference=record_reference,
                allow_bf16_ulp=allow_bf16_ulp,
            )
            self.agent_session_golden_turn2_ref = self.agent_session_suite.golden_turn2_ref_text
            if not mm_ok:
                return False, mm_reason, all_tokens, packed_bytes
            return True, f"{reason_str}+{mm_reason}", all_tokens, packed_bytes

        packed_bytes = b"\n".join(byte_chunks)
        if record_reference:
            self.golden_first_lps = first_lps
            return _finalize_acc(True, "ok")

        if packed_bytes == self.golden_acc_bytes and all_tokens == self.golden_acc_tokens:
            return _finalize_acc(True, "byte_exact")

        if not allow_bf16_ulp:
            for idx, (got, exp) in enumerate(zip(all_tokens, self.golden_acc_tokens)):
                if got != exp:
                    first_diff = next((i for i, (a, b) in enumerate(zip(got, exp)) if a != b), 0)
                    return (
                        False,
                        f"Strict byte-exact mismatch on Golden #{idx} pos {first_diff}: {got[first_diff]} != {exp[first_diff]}",
                        all_tokens,
                        packed_bytes,
                    )
            return False, "UTF-8 output stream differs on host-only edit", all_tokens, packed_bytes

        if self.golden_tf_lps:
            cand_tf = self._query_teacher_forced_logprobs(concurrency=1)
            if cand_tf is None:
                return False, 'Teacher-forced reference is frozen but candidate logprobs are unavailable', all_tokens, packed_bytes
            if cand_tf is not None:
                mean_p_diff, p95_p_diff, mean_w_kl = self._compute_tf_divergence(cand_tf, self.golden_tf_lps)
                if (
                    mean_p_diff <= self.tol_mean_p_diff
                    and mean_w_kl <= self.tol_w_kl
                    and p95_p_diff <= self.tol_p95_p_diff
                ):
                    return _finalize_acc(True, f"lossless_verified(prob_diff={mean_p_diff:.4f},w_kl={mean_w_kl:.4f})")
                return (
                    False,
                    f"Precision degradation blocked: prob_diff={mean_p_diff:.4f} (tol={self.tol_mean_p_diff}, p95={p95_p_diff:.4f}), weighted_KL={mean_w_kl:.4f}",
                    all_tokens,
                    packed_bytes,
                )

        lp0_diffs = [abs(c - r) / max(1.0, abs(r)) for c, r in zip(first_lps, self.golden_first_lps)]
        jaccards = [len(set(got) & set(exp)) / max(1, len(set(got) | set(exp))) for got, exp in zip(all_tokens, self.golden_acc_tokens)]
        mean_lp0 = sum(lp0_diffs) / max(1, len(lp0_diffs))
        mean_jac = sum(jaccards) / max(1, len(jaccards))
        if mean_lp0 <= 0.08 and mean_jac >= 0.35:
            return _finalize_acc(True, f"spec_lossless(lp0_err={mean_lp0:.4f},jac={mean_jac:.2f})")
        return False, f"Speculative precision gate failed (lp0_err={mean_lp0:.4f}, jaccard={mean_jac:.2f})", all_tokens, packed_bytes

    def _current_serving_width(self) -> int:
        """Take the serving width live from launch_cfg (§4.3); never board.tp_size."""
        from redrsi_serve.run_spec import serving_width_from_launch
        nodes = int(getattr(self, "num_nodes", 1) or 1)
        return int(serving_width_from_launch(
            dict(getattr(self, "launch_cfg", {}) or {}),
            decode_host=str(getattr(self, "decode_host", "") or ""),
            prefill_overrides=dict(getattr(self, "prefill_overrides", {}) or {}),
            decode_overrides=dict(getattr(self, "decode_overrides", {}) or {}),
            node_count=nodes if not getattr(self, "peer_hosts", None) else (1 + len(getattr(self, "peer_hosts", []))),
        ) or 1)

    def _write_request_samples(self, client_info: Dict[str, Any]) -> str:
        samples = client_info.get("request_samples") or []
        if not samples:
            return ""
        try:
            out_dir = self.run_dir / "samples"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"speed-{time.time_ns()}-{secrets.token_hex(3)}.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for sample in samples:
                    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            return str(path)
        except Exception:
            return ""

    def _run_speed_subset(
        self,
        inputs: List[List[int]],
        concurrency: int,
        max_tokens_override: Optional[int] = None,
    ) -> Dict[str, float]:
        self._flush_cache()
        out_len = int(max_tokens_override or self.speed_output_len)

        model_id=str(self.launch_cfg.get('served_model_name') or self.launch_cfg.get('model') or self.model_path)
        req_timeout = 900 if self.workload_mode == "offline" else 360
        started_ts=time.time()
        ignore_eos = bool(getattr(self, "ignore_eos", True))
        rows,dt,client_info=asyncio.run(run_requests(
            inputs,concurrency,out_len,self.port,self.engine_kind,model_id,timeout=req_timeout,
            stream=True, ignore_eos=ignore_eos))
        finished_ts=time.time()
        tot_out = sum(r[0] for r in rows)
        tot_in = sum(len(x[0]) if (isinstance(x, tuple) and len(x) == 2) else len(x) for x in inputs)
        errs = sum(0 if r[2] else 1 for r in rows)
        e2es = sorted(r[1] for r in rows)
        p95_idx = min(len(e2es) - 1, int(len(e2es) * 0.95)) if e2es else 0
        width = self._current_serving_width()
        qps = round(max(0, len(rows) - errs) / dt, 3)
        samples_path = self._write_request_samples(client_info)
        result = {
            "latency_ms": round(dt * 1000.0, 2),
            "drain_sec": round(dt, 3),
            "qps": qps,
            "qps_per_card": round(qps / max(1, width), 6),
            "serving_width": width,
            "output_tok_s": round(tot_out / dt, 2),
            "total_tok_s": round((tot_in + tot_out) / dt, 2),
            "e2e_p50_ms": round(e2es[len(e2es) // 2], 1) if e2es else 0.0,
            "e2e_p95_ms": round(e2es[p95_idx], 1) if e2es else 0.0,
            # Streaming instrumentation replaces the old e2e_p50/out_len TPOT proxy.
            "p50_ttft_ms": client_info.get("p50_ttft_ms"),
            "avg_ttft_ms": client_info.get("avg_ttft_ms"),
            "p95_ttft_ms": client_info.get("p95_ttft_ms"),
            "avg_itl_ms": client_info.get("avg_itl_ms"),
            "itl_p99_ms": client_info.get("itl_p99_ms"),
            "avg_tpot_ms": client_info.get("avg_tpot_ms"),
            "p95_tpot_ms": client_info.get("p95_tpot_ms"),
            "stream_metrics_available": bool(client_info.get("stream_metrics_available")),
            "stream_metrics_reason": client_info.get("stream_metrics_reason") or "",
            "itl_unavailable_requests": client_info.get("itl_unavailable_requests", 0),
            "merged_chunk_requests": client_info.get("merged_chunk_requests", 0),
            "cached_tokens": client_info.get("cached_tokens", 0),
            "send_lag_ms": client_info.get("send_lag_ms", 0.0),
            "input_order_digest": client_info.get("input_order_digest") or "",
            "input_sha256": client_info.get("input_sha256") or [],
            "samples_path": samples_path,
            "n_repeats": 1,
            "median_of": [round(dt * 1000.0, 2)],
            "error_rate": errs / max(1, len(rows)),
            "errors":errs,
            "error_types": dict(client_info.get("error_types") or {}),
            "requests":len(rows),
            "client_telemetry":client_info,
            "window_start_ts":started_ts,"window_end_ts":finished_ts,
        }
        try:
            observation = observe_worker_logs(
                self.engine_kind, getattr(self, "_active_log_paths", []),
                started_ts, finished_ts,
                single_replica=int(self.launch_cfg.get("dp_size") or 1) == 1,
            )
            if observation is not None:
                result["worker_observation"] = observation
        except Exception as exc:
            result["worker_observation"] = {
                "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"
            }
        return result

    def _served_model_id(self) -> str:
        return str(self.launch_cfg.get("served_model_name") or self.launch_cfg.get("model") or self.model_path)

    def _run_probe_once(self) -> Dict[str, float]:
        """Short 16-request diagnostic probe; no full-workload latency gate."""
        if getattr(self, "agent_session_suite", None) is not None:
            self._flush_cache()
            return self.agent_session_suite.run_probe(port=self.port, model_id=self._served_model_id())
        return self._run_speed_subset(
            self.golden_probe_inputs,
            concurrency=min(16, self.speed_concurrency),
            max_tokens_override=min(64, self.speed_output_len),
        )

    def _run_matched_wave_screen(self) -> Dict[str, float]:
        """Fast Rung-1 isomorphic screen (~3-8s): half-wave of exact `golden_speed_inputs` prompt shapes."""
        if getattr(self, "agent_session_suite", None) is not None:
            self._flush_cache()
            return self.agent_session_suite.run_wave_screen(port=self.port, model_id=self._served_model_id())
        half_c = max(8, min(24, (self.speed_concurrency // 2) or 8))
        n_wave = min(len(self.golden_speed_inputs), half_c)
        return self._run_speed_subset(
            self.golden_speed_inputs[:n_wave],
            concurrency=min(n_wave, self.speed_concurrency),
            max_tokens_override=min(48, self.speed_output_len),
        )

    def _run_speed_once(self) -> Dict[str, float]:
        if getattr(self, "agent_session_suite", None) is not None:
            self._flush_cache()
            result = self.agent_session_suite.run_full_suite(port=self.port, model_id=self._served_model_id())
            try:
                observation = observe_worker_logs(
                    self.engine_kind, getattr(self, "_active_log_paths", []),
                    float(result.get("window_start_ts") or time.time()),
                    float(result.get("window_end_ts") or time.time()),
                    single_replica=int(self.launch_cfg.get("dp_size") or 1) == 1,
                )
                if observation is not None:
                    result["worker_observation"] = observation
            except Exception as exc:
                result["worker_observation"] = {
                    "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"
                }
            self.latest_full_workload_observation = result.get("worker_observation")
            self.latest_agent_session_breakdown = dict(result)
            return result
        result=self._run_speed_subset(self.golden_speed_inputs, concurrency=self.speed_concurrency)
        self.latest_full_workload_observation=result.get('worker_observation')
        return result

    # ------------------------------------------------ All-Node Hot-Swap & Fast Eval
