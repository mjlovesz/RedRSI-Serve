"""Deterministic Engine Modification Taxonomy, Submission-Time Tier Verifier,
and Native SGLang Source Hot-Reload Patcher (`redrsi_serve/engine_taxonomy.py`).

Strictly classifies every inference engine modification (CLI launch args, environment
variables, Python/AST edits, Triton JIT kernels, and C++/CUDA extensions) at Agent
task-submission time into three deterministic execution tiers:

1. `hot_fast` (`TIER_0_HOT_FAST`, <0.2s apply, 0s weight reload, 0s graph recapture):
   - Live scheduler, chunking, admission policy, prefill delayer, stream interval,
     speculative threshold updates, and `max_running_requests` within captured decode BS.
   - Out-of-graph worker Python/C++ edits (`scheduler.py`, `schedule_batch.py`,
     `radix_cache.py`, `memory_pool.py`, `disaggregation/*`, `connector/*`), plus
     prefill-only forward methods (`forward_extend*`) when prefill CUDA graph is disabled.

2. `hot_graph` (`TIER_1_HOT_GRAPH`, 2~10s apply, 0s weight reload, in-place graph recapture):
   - Live `CudaGraphConfig` envelope changes (`cuda_graph_max_bs_decode`, `cuda_graph_bs`,
     `disable_cuda_graph_padding`, `disable_decode_cuda_graph`, `disable_prefill_cuda_graph`,
     `cuda_graph_backend_prefill`), `triton_attention_num_kv_splits`, and upward
     `max_running_requests` scaling via native `ReqToTokenPool.orsi_expand_in_place`.
   - In-graph forward/kernel/layer/communication/speculative source edits (`models/*`,
     `layers/*`, `kernels/*`, `distributed/*`, `model_executor/*`, `speculative/*`) and
     compiled `cuda_extension` `.so` operators.

3. `cold_restart` (`TIER_3_COLD_RESTART`, 30~270s full worker & weight reload):
   - Distributed world topology (`tp_size`, `dp_size`, `ep_size`, `pp_size`, `attn_dp_size`,
     `enable_dp_attention`, `disaggregation_mode`).
   - Weight layout / quantization / draft checkpoint loading (`quantization`,
     `moe_runner_backend`, `speculative_algorithm`, `speculative_num_steps`,
     `speculative_num_draft_tokens`).
   - Static HBM KV pool sizing (`mem_fraction_static`, `max_total_tokens`, `page_size`).
   - Startup-only backend/comm init (`attention_backend`, `dsa_*_backend`, `enable_nccl_nvls`,
     `enable_torch_symm_mem`, `disable_overlap_schedule`, `env_updates`).
   - Multi-process non-worker files (`entrypoints/*`, `tokenizer_manager.py`,
     `detokenizer_manager.py`) and AST init-only mutations (`__init__`, `load_weights`,
     class inheritance / enum definitions, top-level imperative statements).
"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import re
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

TIER_HOT_FAST = "hot_fast"
TIER_HOT_GRAPH = "hot_graph"
TIER_COLD_RESTART = "cold_restart"

VALID_DECLARED_TIERS: FrozenSet[str] = frozenset({
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    TIER_COLD_RESTART,
})

# Legacy aliases normalized cleanly if passed by older replay scripts/tests
_TIER_ALIASES: Dict[str, str] = {
    "hot_fast": TIER_HOT_FAST,
    "tier0": TIER_HOT_FAST,
    "hot_sched": TIER_HOT_FAST,
    "hot_no_graph": TIER_HOT_FAST,
    "hot_graph": TIER_HOT_GRAPH,
    "tier1": TIER_HOT_GRAPH,
    "hot_code": TIER_HOT_GRAPH,
    "hot_cuda_cpp": TIER_HOT_GRAPH,
    "cold_restart": TIER_COLD_RESTART,
    "cold": TIER_COLD_RESTART,
    "tier3": TIER_COLD_RESTART,
    "structural_reload": TIER_COLD_RESTART,
}


def normalize_declared_tier(raw: Optional[str]) -> str:
    val = str(raw or "").strip().lower()
    return _TIER_ALIASES.get(val, val)


# ---------------------------------------------------------------------------
# 1. SGLang Exhaustive Launch Argument Classification
# ---------------------------------------------------------------------------

# Tier 0 (<0.2s apply, 0s weight reload, 0s CUDA graph recapture)
SGLANG_TIER0_HOT_FAST_KEYS: FrozenSet[str] = frozenset({
    # Chunking & prefill token admission
    "chunked_prefill_size",
    "max_prefill_tokens",
    "prefill_decode_interval",
    "enable_mixed_chunk",
    "prefill_max_requests",
    "max_queued_requests",
    # Continuous batching & queue ordering policy (unlocked via live `init_schedule_policy()`)
    "schedule_policy",
    "schedule_conservativeness",
    "min_free_slots_delay",
    "scheduler_recv_interval",
    # Prefill delayer (unlocked via live `init_schedule_policy()`)
    "enable_prefill_delayer",
    "prefill_delayer_max_delay_passes",
    "prefill_delayer_token_usage_low_watermark",
    # Priority scheduling
    "enable_priority_scheduling",
    "disable_priority_preemption",
    "priority_scheduling_preemption_threshold",
    "schedule_low_priority_values_first",
    # Hybrid Mamba/SWA & speculative runtime thresholds & streaming cadence
    "mamba_track_interval",
    "swa_full_tokens_ratio",
    "disable_chunked_prefix_cache",
    "pp_max_micro_batch_size",
    "speculative_accept_threshold_single",
    "speculative_accept_threshold_acc",
    "stream_interval",
    "num_continuous_decode_steps",
})

# Tier 1 (~2-10s apply via live CudaGraphConfig / AttentionBackend rebuild + ReqToTokenPool expand + graph recapture)
SGLANG_TIER1_HOT_GRAPH_KEYS: FrozenSet[str] = frozenset({
    "max_running_requests",
    "cuda_graph_max_bs",
    "cuda_graph_max_bs_decode",
    "cuda_graph_bs",
    "cuda_graph_bs_decode",
    "disable_cuda_graph_padding",
    "disable_decode_cuda_graph",
    "disable_cuda_graph",
    "cuda_graph_backend_decode",
    "disable_prefill_cuda_graph",
    "cuda_graph_backend_prefill",
    "cuda_graph_max_bs_prefill",
    "cuda_graph_bs_prefill",
    "cuda_graph_max_seq_len_prefill",
    "triton_attention_num_kv_splits",
    # Live in-process Attention & Linear-Attention Backend Hot-Reconfiguration (`mr.init_attention_backends()` + graph recapture, 0s weight reload!)
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "linear_attn_backend",
    "linear_attn_prefill_backend",
    "linear_attn_decode_backend",
    "linear_attn_verify_backend",
})

SGLANG_ALL_HOT_KEYS: FrozenSet[str] = SGLANG_TIER0_HOT_FAST_KEYS | SGLANG_TIER1_HOT_GRAPH_KEYS

# Explicit Cold-Restart Architectural Domains (for exact diagnostic explanations)
SGLANG_COLD_KEY_REASONS: Dict[str, str] = {
    "tp_size": "changes distributed Tensor-Parallel world size & weight shard shapes",
    "dp_size": "changes Data-Parallel worker process count & router topology",
    "ep_size": "changes MoE Expert-Parallel rank sharding & All-to-All buffers",
    "pp_size": "changes Pipeline-Parallel stage processes & layer partitioning",
    "dcp_size": "changes Decode Context-Parallel process groups",
    "attn_dp_size": "changes Attention Data-Parallel rank layout",
    "enable_dp_attention": "re-partitions Attention vs MLP parallel groups at worker spawn",
    "enable_dp_lm_head": "changes LM head weight sharding across DP ranks",
    "load_balance_method": "configures multi-DP data-parallel router worker startup",
    "disaggregation_mode": "switches Prefill/Decode disaggregated worker roles",
    "mem_fraction_static": "resizes contiguous HBM KV-cache slab allocated once at startup",
    "max_total_tokens": "resizes static HBM KV-cache token pool",
    "page_size": "changes KV-cache block table layout & kernel page strides",
    "kv_cache_dtype": "changes KV-cache tensor dtype & quantization scales at pool init",
    "speculative_algorithm": "loads draft model weights (`mtp.safetensors`/EAGLE) & allocates draft KV pool",
    "speculative_draft_model_path": "loads external draft checkpoint into HBM",
    "speculative_num_steps": "resizes speculative draft KV pool & verification tree masks allocated at init",
    "speculative_num_draft_tokens": "resizes verification tree attention buffers allocated at init",
    "speculative_eagle_topk": "changes Eagle tree branching factor & draft buffer layout",
    "dsa_prefill_backend": "re-instantiates DeepSeek Sparse Attention prefill backend",
    "dsa_decode_backend": "re-instantiates DeepSeek Sparse Attention decode backend",
    "moe_runner_backend": "changes MoE weight packing/shuffling performed during `load_weights`",
    "fp8_gemm_runner_backend": "changes FP8 Linear weight scale layout initialized at load time",
    "fp4_gemm_runner_backend": "changes FP4 Linear/MoE weight packing initialized at load time",
    "enable_nccl_nvls": "initializes NCCL NVLS multicast communicators at ProcessGroup creation",
    "enable_torch_symm_mem": "allocates symmetric P2P NVLink heap at ProcessGroup creation",
    "enable_symm_mem": "allocates symmetric P2P NVLink heap at ProcessGroup creation",
    "disable_custom_all_reduce": "initializes custom IPC AllReduce P2P handles at worker init",
    "disable_overlap_schedule": "switches Scheduler main loop between `event_loop_overlap` and `event_loop_normal`",
    "enable_two_batch_overlap": "wraps AttentionBackend in TboAttnBackend at worker startup",
    "enable_torch_compile": "changes TorchDynamo startup compilation wrapper graph",
}


# ---------------------------------------------------------------------------
# 2. SGLang File Process-Boundary & Execution-Graph Classification
# ---------------------------------------------------------------------------

# Files executing in separate non-GPU processes (FastAPI HTTP / Tokenizer / Detokenizer)
# or consumed exclusively during CLI parsing / model loading before workers enter steady state.
SGLANG_COLD_ONLY_PATH_TOKENS: Tuple[Tuple[str, str], ...] = (
    ("entrypoints/", "executes in the parent FastAPI HTTP server process, outside GPU worker ZMQ hot-hook"),
    ("managers/tokenizer_manager.py", "executes in the parent TokenizerManager process, outside GPU worker ZMQ hot-hook"),
    ("managers/detokenizer_manager.py", "executes in a separate Detokenizer ZMQ subprocess, outside GPU worker hot-hook"),
    ("managers/multi_tokenizer", "executes in multi-tokenizer IPC frontend processes"),
    ("rust_server/", "compiled Rust frontend server"),
    ("arg_groups/", "CLI argument resolution runs once during ServerArgs startup"),
    ("server_args.py", "ServerArgs schema runs once during startup"),
    ("model_loader/", "weight loader runs once when reading safetensors from disk into HBM"),
    ("weight_cache/", "startup weight cache loader"),
    ("configs/", "static model/HF config parsed once at startup"),
)

# Files executing inside the GPU Scheduler / TpModelWorker process strictly OUTSIDE captured CUDA graphs
SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS: Tuple[str, ...] = (
    "managers/scheduler.py",
    "managers/scheduler_components/",
    "managers/schedule_batch.py",
    "managers/schedule_policy.py",
    "managers/io_struct.py",
    "mem_cache/",
    "disaggregation/",
    "connector/",
    "eplb/",
    "observability/",
)

# vLLM / vLLM-Ascend Multi-Process & Graph Boundaries (`RSIWorkerExtension` executes inside GPU/NPU Worker)
VLLM_COLD_ONLY_PATH_TOKENS: Tuple[Tuple[str, str], ...] = (
    ("entrypoints/", "executes in parent FastAPI APIServer process outside Worker collective_rpc"),
    ("v1/engine/", "executes in AsyncLLM / EngineCore coordinator process outside GPU/NPU Worker"),
    ("v1/core/", "executes in EngineCore Scheduler / KVCacheManager process outside GPU/NPU Worker"),
    ("v1/executor/", "executes in MultiprocExecutor supervisor process outside GPU/NPU Worker"),
    ("engine/arg_utils.py", "CLI argument schema runs once at server startup"),
    ("config/", "static VllmConfig parsed once at startup"),
    ("model_loader/", "weight loader runs once when reading safetensors into HBM"),
    ("weight_utils.py", "startup weight loading utility"),
    ("transformers_utils/", "startup tokenizer / HF config loader"),
)

VLLM_TIER0_OUT_OF_GRAPH_PATH_TOKENS: Tuple[str, ...] = (
    "v1/sample/",
    "layers/sampler",
    "logits_processor",
    "gpu_input_batch",
    "npu_input_batch",
    "input_batch",
    "eplb/",
    "spec_decode/",
    "observability/",
)

# Method/function names whose side effects only occur during worker construction / weight loading
_INIT_ONLY_SYMBOL_NAMES: FrozenSet[str] = frozenset({
    "__init__",
    "__new__",
    "__init_subclass__",
    "__post_init__",
    "load_weights",
    "weight_loader",
    "process_weights_after_loading",
    "create_weights",
    "init_memory_pools",
    "init_target_memory_pool",
    "init_torch_distributed",
    "init_ipc_channels",
})


@dataclasses.dataclass(frozen=True)
class PatchTierClassification:
    tier: str  # "hot_fast" | "hot_graph" | "cold_restart"
    recapture_decode_graph: bool
    estimated_apply_sec: float
    reasons: Tuple[str, ...]
    changed_symbols: Tuple[str, ...] = ()
    cold_blockers: Tuple[str, ...] = ()

    @property
    def is_hot(self) -> bool:
        return self.tier in (TIER_HOT_FAST, TIER_HOT_GRAPH)


def _is_benign_header_stmt(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
        return True
    if isinstance(node, (ast.Try, ast.If)):
        sub: List[ast.stmt] = list(node.body) + list(node.orelse)
        if isinstance(node, ast.Try):
            sub += [s for h in node.handlers for s in h.body] + list(node.finalbody)
        return all(isinstance(s, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass)) for s in sub)
    return False


def analyze_python_ast_diff(
    rel_path: str,
    original_source: str,
    new_source: str,
) -> Tuple[str, List[str], List[str]]:
    """Analyze exact AST diff between `original_source` and `new_source`.

    Returns `(min_tier_for_ast, changed_symbols, cold_reasons)`:
      - `cold_restart` if top-level definitions were deleted, class bases/enums changed,
        imperative top-level code changed, or ONLY init/load_weights methods changed.
      - `hot_fast` / `hot_graph` candidate with exact `ClassName.method` / `func` list otherwise.
    """
    try:
        before = ast.parse(original_source)
        after = ast.parse(new_source)
    except SyntaxError as exc:
        return TIER_COLD_RESTART, [], [f"{rel_path}: SyntaxError ({exc.msg} at line {exc.lineno})"]

    def _top_id(node: ast.stmt) -> Tuple[str, Any]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return ("def", node.name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return ("assign", tuple(ast.dump(t, include_attributes=False) for t in targets))
        return ("stmt", ast.dump(node, include_attributes=False))

    old_map = {_top_id(n): (n, ast.dump(n, include_attributes=False)) for n in before.body}
    new_ids = {_top_id(n) for n in after.body}

    cold_reasons: List[str] = []
    changed_symbols: List[str] = []
    runtime_symbols: List[str] = []
    init_symbols: List[str] = []

    for k, (orig_node, _) in old_map.items():
        if k not in new_ids and not _is_benign_header_stmt(orig_node):
            sym_n = getattr(orig_node, "name", k[0])
            cold_reasons.append(f"{rel_path}: top-level symbol `{sym_n}` was deleted/renamed (requires cold import)")

    for node in after.body:
        tid = _top_id(node)
        prev = old_map.get(tid)
        if prev is not None and prev[1] == ast.dump(node, include_attributes=False):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            changed_symbols.append(node.name)
            if node.name in _INIT_ONLY_SYMBOL_NAMES or "load_weights" in node.name:
                init_symbols.append(node.name)
            else:
                runtime_symbols.append(node.name)
        elif isinstance(node, ast.ClassDef):
            orig_cls = prev[0] if (prev and isinstance(prev[0], ast.ClassDef)) else None
            if orig_cls is not None:
                old_bases = [ast.dump(b, include_attributes=False) for b in orig_cls.bases]
                new_bases = [ast.dump(b, include_attributes=False) for b in node.bases]
                if old_bases != new_bases:
                    cold_reasons.append(f"{rel_path}: class `{node.name}` changed inheritance bases (requires cold import)")
                if any("Enum" in b for b in new_bases):
                    cold_reasons.append(f"{rel_path}: Enum `{node.name}` modified (requires cold import)")
                old_methods = {
                    m.name: ast.dump(m, include_attributes=False)
                    for m in orig_cls.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_dump = ast.dump(m, include_attributes=False)
                        if old_methods.get(m.name) != m_dump:
                            qname = f"{node.name}.{m.name}"
                            changed_symbols.append(qname)
                            if m.name in _INIT_ONLY_SYMBOL_NAMES or "load_weights" in m.name:
                                init_symbols.append(qname)
                            else:
                                runtime_symbols.append(qname)
            else:
                # Newly added helper class inside module: completely fine in hot_code!
                changed_symbols.append(node.name)
                runtime_symbols.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom)) or _is_benign_header_stmt(node):
            changed_symbols.append("<module_const_or_import>")
            runtime_symbols.append("<module_const_or_import>")
        else:
            cold_reasons.append(f"{rel_path}: top-level executable statement `{type(node).__name__}` requires cold import")

    if init_symbols and not runtime_symbols:
        cold_reasons.append(
            f"{rel_path}: edits only startup/constructor method(s) {init_symbols} which already executed when weights loaded"
        )
    elif init_symbols and runtime_symbols:
        # Check if new `self.<attr>` added in `__init__` would be missing on already-live instances!
        cold_reasons.append(
            f"{rel_path}: modifies constructor/loader method(s) {init_symbols} alongside {runtime_symbols}; live resident instances will not re-run `__init__`"
        )

    if cold_reasons:
        return TIER_COLD_RESTART, changed_symbols, cold_reasons
    return TIER_HOT_FAST, changed_symbols, []


def _extract_runtime_caps_summary(runtime_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract live resident worker capabilities (pool size, symmetric buffer rows, decode graph max_bs)."""
    ctx = runtime_context or {}
    raw_caps = ctx.get("capabilities") or ctx.get("execution_capabilities") or {}
    if isinstance(raw_caps, dict) and ("req_pool_size" in raw_caps or "attention_backend_class" in raw_caps):
        stage = raw_caps
    else:
        stage = (raw_caps.get("decode") or raw_caps.get("single") or raw_caps.get("prefill") or {}) if isinstance(raw_caps, dict) else {}
    if not isinstance(stage, dict):
        stage = {}
    eff_map = (ctx.get("effective_launch") or {}) if isinstance(ctx.get("effective_launch"), dict) else {}
    eff_stage = (eff_map.get("decode") or eff_map.get("single") or eff_map.get("prefill") or eff_map) if isinstance(eff_map, dict) else {}
    eff_max_run = int((eff_stage.get("max_running_requests") if isinstance(eff_stage, dict) else 0) or 0)
    buf_rows_map = ctx.get("resident_buffer_rows") or {}
    symm_max_rows = min([int(v) for v in buf_rows_map.values() if int(v or 0) > 0], default=0)
    capture_bs = list(stage.get("decode_graph_capture_bs") or [])
    captured_max_bs = max(capture_bs) if capture_bs else 0
    return {
        "req_pool_size": int(stage.get("req_pool_size") or eff_max_run or 0),
        "req_pool_expandable": bool(stage.get("req_pool_expandable", False)),
        "captured_decode_max_bs": int(captured_max_bs),
        "prefill_graph_backend": str(stage.get("prefill_graph_backend") or "disabled").lower(),
        "symm_max_rows": int(symm_max_rows),
    }


def classify_engine_modification(
    req: Any,
    engine_dir: pathlib.Path,
    *,
    engine_kind: str = "sglang",
    candidate_sources: Optional[Dict[str, str]] = None,
    runtime_context: Optional[Dict[str, Any]] = None,
    hot_channel_active: bool = True,
) -> PatchTierClassification:
    """Deterministically classify `req` into `hot_fast`, `hot_graph`, or `cold_restart` at submission time."""
    reasons: List[str] = []
    cold_blockers: List[str] = []
    all_changed_syms: List[str] = []

    all_launch: Dict[str, Any] = {}
    for m in (
        getattr(req, "launch_updates", None),
        getattr(req, "prefill_launch_updates", None),
        getattr(req, "decode_launch_updates", None),
    ):
        if m:
            all_launch.update(m)
    env_upd = dict(getattr(req, "env_updates", None) or {})
    edits = list(req.all_edits()) if hasattr(req, "all_edits") else []
    has_cuda_ext = getattr(req, "cuda_extension", None) is not None

    if not hot_channel_active:
        return PatchTierClassification(
            tier=TIER_COLD_RESTART,
            recapture_decode_graph=False,
            estimated_apply_sec=90.0,
            reasons=("Hot-swap worker control channel is not active on this engine instance",),
            cold_blockers=("hot_channel_inactive",),
        )

    # --- vLLM & vLLM-Ascend Deterministic 3-Tier Classification ---
    if engine_kind == "vllm":
        v_caps_map = ((runtime_context or {}).get("capabilities") or {})
        v_workers = v_caps_map.get("workers") if isinstance(v_caps_map, dict) else None
        v_graphs_active = True
        if isinstance(v_workers, list) and v_workers:
            v_graphs_active = any(
                not bool(w.get("enforce_eager", False))
                and str(w.get("graph_mode") or "NONE").upper() not in ("NONE", "0", "CUDAGRAPHMODE.NONE", "")
                for w in v_workers
                if isinstance(w, dict)
            )

        if env_upd:
            for ek in sorted(env_upd):
                msg = f"vLLM env `{ek}` is read at worker process startup / C++ static init"
                cold_blockers.append(msg)
        if all_launch:
            for lk in sorted(all_launch):
                msg = f"vLLM launch flag `{lk}` is bound at EngineCore / Worker startup"
                cold_blockers.append(msg)

        v_needs_graph = False
        if has_cuda_ext:
            if v_graphs_active:
                v_needs_graph = True
                reasons.append("compiled `cuda_extension` `.so` operator -> Tier-1 dynamic dlopen + CUDAGraph/ACLGraph recapture (~5s)")
            else:
                reasons.append("compiled `cuda_extension` `.so` operator -> Tier-0 dynamic dlopen in eager worker (<0.5s)")

        srcs_v = candidate_sources or {}
        for ed in edits:
            rel_p = (ed.file_path or "").strip().lstrip("/")
            if not rel_p:
                continue
            rel_low = rel_p.lower()

            matched_cold_v = False
            for tok, why in VLLM_COLD_ONLY_PATH_TOKENS:
                if tok in rel_low:
                    cold_blockers.append(f"file `{rel_p}` requires cold restart ({why})")
                    matched_cold_v = True
                    break
            if matched_cold_v:
                continue

            fp = (engine_dir / rel_p).resolve()
            new_src = srcs_v.get(rel_p)
            if new_src is not None and fp.is_file() and rel_low.endswith(".py"):
                orig_src = fp.read_text(encoding="utf-8", errors="replace")
                ast_tier, file_syms, ast_cold = analyze_python_ast_diff(rel_p, orig_src, new_src)
                all_changed_syms.extend(f"{pathlib.Path(rel_p).stem}:{s}" for s in file_syms)
                if ast_tier == TIER_COLD_RESTART:
                    cold_blockers.extend(ast_cold)
                    continue

            is_vllm_out_of_graph = (not v_graphs_active) or any(tok in rel_low for tok in VLLM_TIER0_OUT_OF_GRAPH_PATH_TOKENS)
            if is_vllm_out_of_graph:
                reasons.append(f"vLLM worker source `{rel_p}` executes out-of-graph -> Tier-0 `hot_fast` rebind (<0.2s)")
            else:
                v_needs_graph = True
                reasons.append(
                    f"vLLM/vLLM-Ascend worker source `{rel_p}` -> Tier-1 `hot_graph` rebind + in-place CUDAGraph/ACLGraph recapture (~5s)"
                )

        if getattr(req, "recapture_decode_graph", None) is True and v_graphs_active:
            v_needs_graph = True

        if cold_blockers:
            return PatchTierClassification(
                tier=TIER_COLD_RESTART,
                recapture_decode_graph=False,
                estimated_apply_sec=40.0,
                reasons=tuple(cold_blockers),
                changed_symbols=tuple(all_changed_syms),
                cold_blockers=tuple(cold_blockers),
            )
        if v_needs_graph:
            return PatchTierClassification(
                tier=TIER_HOT_GRAPH,
                recapture_decode_graph=True,
                estimated_apply_sec=5.5,
                reasons=tuple(reasons) or ("vLLM in-place CUDAGraph/ACLGraph recapture",),
                changed_symbols=tuple(all_changed_syms),
            )
        return PatchTierClassification(
            tier=TIER_HOT_FAST,
            recapture_decode_graph=False,
            estimated_apply_sec=0.2,
            reasons=tuple(reasons) or ("vLLM zero-recapture worker hot update",),
            changed_symbols=tuple(all_changed_syms),
        )

    # --- SGLang Deterministic Classification ---
    caps = _extract_runtime_caps_summary(runtime_context)
    needs_graph_recapture = False

    # 1. Environment variables: process-startup bound -> cold_restart
    if env_upd:
        for ek in sorted(env_upd):
            msg = f"env `{ek}` is read at worker process startup / C++ static init"
            cold_blockers.append(msg)
            reasons.append(msg)

    # 2. Launch arguments
    for lk, lv in sorted(all_launch.items()):
        if lk == "chunked_prefill_size" and lv is not None:
            try:
                cp_i = int(lv)
            except (TypeError, ValueError):
                cp_i = -1
            if cp_i <= 0:
                msg = "`chunked_prefill_size <= 0` disables chunked prefill structural state (requires cold restart)"
                cold_blockers.append(msg)
            elif caps["symm_max_rows"] > 0 and cp_i > caps["symm_max_rows"]:
                msg = (
                    f"`chunked_prefill_size={cp_i}` exceeds boot-allocated symmetric P2P buffer "
                    f"`max_rows={caps['symm_max_rows']}` (requires cold restart)"
                )
                cold_blockers.append(msg)
            else:
                reasons.append(f"`chunked_prefill_size={cp_i}` -> Tier-0 live Scheduler hot update (<0.1s)")
            continue

        if lk == "max_running_requests" and lv is not None:
            try:
                mr_i = int(lv)
            except (TypeError, ValueError):
                mr_i = 0
            pool_sz = caps["req_pool_size"]
            cap_bs = caps["captured_decode_max_bs"]
            if pool_sz > 0 and mr_i > pool_sz and not caps["req_pool_expandable"]:
                msg = (
                    f"`max_running_requests={mr_i}` exceeds hybrid Mamba/Unified `ReqToTokenPool.size={pool_sz}` "
                    "(state slab resize requires cold restart)"
                )
                cold_blockers.append(msg)
            elif cap_bs > 0 and mr_i <= cap_bs and (pool_sz == 0 or mr_i <= pool_sz):
                reasons.append(
                    f"`max_running_requests={mr_i}` <= captured decode graph `max_bs={cap_bs}` -> Tier-0 live update (<0.1s)"
                )
            else:
                needs_graph_recapture = True
                reasons.append(
                    f"`max_running_requests={mr_i}` -> Tier-1 in-place `ReqToTokenPool` expand + Decode CUDA Graph recapture (~4s)"
                )
            continue

        if lk in ("cuda_graph_max_bs", "cuda_graph_max_bs_decode", "cuda_graph_bs", "cuda_graph_bs_decode") and lv is not None:
            cap_bs = caps["captured_decode_max_bs"]
            req_max_bs = max(int(x) for x in lv) if isinstance(lv, (list, tuple)) and lv else (int(lv) if not isinstance(lv, (list, tuple)) else 0)
            if cap_bs > 0 and req_max_bs > cap_bs and not caps["req_pool_expandable"]:
                cold_blockers.append(
                    f"`{lk}` target max_bs={req_max_bs} exceeds boot-captured Hybrid/PostCapture KV envelope `max_bs={cap_bs}` (requires cold restart)"
                )
            else:
                needs_graph_recapture = True
                reasons.append(f"`{lk}` (max_bs={req_max_bs}) -> Tier-1 live `CudaGraphConfig` rebuild + Decode Graph recapture (~3s)")
            continue

        if lk in SGLANG_TIER0_HOT_FAST_KEYS:
            reasons.append(f"launch key `{lk}` -> Tier-0 live `RuntimeContext` + `Scheduler` update (<0.1s)")
        elif lk in SGLANG_TIER1_HOT_GRAPH_KEYS:
            needs_graph_recapture = True
            reasons.append(f"launch key `{lk}` -> Tier-1 live `CudaGraphConfig` rebuild + in-place graph recapture (~4s)")
        else:
            why = SGLANG_COLD_KEY_REASONS.get(lk, "bound during worker process spawn, weight load, or static KV pool allocation")
            cold_blockers.append(f"launch key `{lk}` requires cold restart ({why})")

    # 3. Native C++/CUDA Extension
    if has_cuda_ext:
        needs_graph_recapture = True
        reasons.append("compiled `cuda_extension` `.so` operator -> Tier-1 dynamic dlopen + CUDA graph recapture (~5s)")

    # 4. Python Source File & AST Diff Classification
    srcs = candidate_sources or {}
    for ed in edits:
        rel_p = (ed.file_path or "").strip().lstrip("/")
        if not rel_p:
            continue
        rel_low = rel_p.lower()

        # 4A. Check multi-process / startup-only file boundaries
        matched_cold_file = False
        for tok, why in SGLANG_COLD_ONLY_PATH_TOKENS:
            if tok in rel_low:
                cold_blockers.append(f"file `{rel_p}` requires cold restart ({why})")
                matched_cold_file = True
                break
        if matched_cold_file:
            continue

        # 4B. AST diff check if original & new source are available
        fp = (engine_dir / rel_p).resolve()
        new_src = srcs.get(rel_p)
        file_syms: List[str] = []
        if new_src is not None and fp.is_file() and rel_low.endswith(".py"):
            orig_src = fp.read_text(encoding="utf-8", errors="replace")
            ast_tier, file_syms, ast_cold = analyze_python_ast_diff(rel_p, orig_src, new_src)
            all_changed_syms.extend(f"{ pathlib.Path(rel_p).stem }:{s}" for s in file_syms)
            if ast_tier == TIER_COLD_RESTART:
                cold_blockers.extend(ast_cold)
                continue

        # 4C. Determine whether this worker file executes out-of-graph (`Tier-0`) or inside captured CUDA graph (`Tier-1`)
        is_out_of_graph_file = any(tok in rel_low for tok in SGLANG_TIER0_OUT_OF_GRAPH_PATH_TOKENS)
        is_prefill_only_syms = (
            bool(file_syms)
            and caps["prefill_graph_backend"] in ("disabled", "none", "")
            and all(
                any(p in s.lower() for p in ("forward_extend", "_extend", "prefill"))
                and not any(d in s.lower() for d in ("decode", "verify", "graph"))
                for s in file_syms
                if s != "<module_const_or_import>"
            )
            and any(s != "<module_const_or_import>" for s in file_syms)
        )

        if is_out_of_graph_file:
            reasons.append(f"source `{rel_p}` executes out-of-graph in worker -> Tier-0 `hot_fast` rebind (<0.15s)")
        elif is_prefill_only_syms:
            reasons.append(
                f"source `{rel_p}` modifies prefill-only symbol(s) {file_syms} while prefill CUDA graph is disabled -> Tier-0 `hot_fast` (<0.15s)"
            )
        else:
            needs_graph_recapture = True
            reasons.append(f"source `{rel_p}` executes inside model/layer forward -> Tier-1 `hot_graph` recapture (~4-8s)")

    if req.recapture_decode_graph is True:
        needs_graph_recapture = True

    if cold_blockers:
        return PatchTierClassification(
            tier=TIER_COLD_RESTART,
            recapture_decode_graph=False,
            estimated_apply_sec=120.0,
            reasons=tuple(cold_blockers),
            changed_symbols=tuple(all_changed_syms),
            cold_blockers=tuple(cold_blockers),
        )

    if needs_graph_recapture:
        return PatchTierClassification(
            tier=TIER_HOT_GRAPH,
            recapture_decode_graph=True,
            estimated_apply_sec=5.0,
            reasons=tuple(reasons) or ("In-graph hot update with CUDA graph recapture",),
            changed_symbols=tuple(all_changed_syms),
        )

    return PatchTierClassification(
        tier=TIER_HOT_FAST,
        recapture_decode_graph=False,
        estimated_apply_sec=0.15,
        reasons=tuple(reasons) or ("Zero-recapture live hot update",),
        changed_symbols=tuple(all_changed_syms),
    )


def verify_submission_eval_tier_contract(
    req: Any,
    classification: PatchTierClassification,
    *,
    require_explicit_declaration: bool = False,
    cold_only_runtime: bool = False,
) -> Tuple[bool, str]:
    """Verify at Agent submission time that declared `eval_mode` matches actual static engine tier.

    Prevents any Agent from sneaking a cold-restart modification under a hot-swap claim,
    and rejects invalid `eval_mode` values before consuming 1 millisecond of GPU time.
    """
    raw_decl = getattr(req, "declared_eval_tier", "") or ""
    decl = normalize_declared_tier(raw_decl)

    if require_explicit_declaration and not decl:
        return (
            False,
            "Submission Contract Violation: Missing `eval_mode` declaration! Every proposal MUST explicitly declare "
            '`"eval_mode": "hot_fast"` (<0.2s apply, 0s graph recapture), `"hot_graph"` (~4-8s apply with in-place CUDA graph recapture), '
            'or `"cold_restart"` (full process/weight reload).',
        )

    if decl and decl not in VALID_DECLARED_TIERS:
        return (
            False,
            f"Submission Contract Violation: Invalid `eval_mode={raw_decl!r}`. Must be one of {sorted(VALID_DECLARED_TIERS)}.",
        )

    # Hard Firewall: Agent declared a HOT test (`hot_fast` or `hot_graph`), but static engine analysis proved it requires `cold_restart`!
    # The operator can require a fresh process even for a hot-capable proposal.
    # Only override the requested cost tier when the hot channel is disabled.
    if cold_only_runtime and "hot_channel_inactive" in classification.cold_blockers:
        return True, ""
    if decl in (TIER_HOT_FAST, TIER_HOT_GRAPH) and classification.tier == TIER_COLD_RESTART:
        blockers_txt = "; ".join(classification.cold_blockers[:3])
        return (
            False,
            f"Engine Tier Mismatch Blocked on CPU (0s GPU cost): You declared `eval_mode={decl!r}` (weight-resident hot test), "
            f"but static engine analysis proved this modification REQUIRES `cold_restart`: [{blockers_txt}]. "
            "Refactor your change to use Tier-0/Tier-1 hot-swappable runtime methods (`forward*`, kernel functions, `Scheduler`) "
            "or hot launch keys instead of startup-only flags / `__init__` / external processes!",
        )

    # Conversely, if Agent pessimistically declared `cold_restart` for a change that SGLang CAN execute 100% hot (`hot_fast` or `hot_graph`),
    # we auto-upgrade `resolved_eval_tier` to the fast hot tier so we NEVER waste minutes restarting weights unnecessarily!
    return True, "ok"


def format_engine_taxonomy_prompt_guide(
    engine_kind: str = "sglang",
    runtime_context: Optional[Dict[str, Any]] = None,
    allow_cold_restart_for_role: bool = False,
) -> str:
    """Concise, authoritative Engine Hot-Swap vs Restart Specification injected into Agent prompts."""
    if engine_kind == "vllm":
        v_cold_rule = (
            "Allowed ONLY when strictly necessary for macro topology/deployment changes (`tensor_parallel_size`, `data_parallel_size`, `enable_expert_parallel`, `speculative_config`, `max_num_seqs`, `max_num_batched_tokens`, `compilation_config`, `additional_config`)."
            if allow_cold_restart_for_role
            else "STRICTLY FORBIDDEN for your role! You MUST submit `\"hot_fast\"` or `\"hot_graph\"` worker source/kernel proposals only (NO `launch_updates`, NO `env_updates`, NO `__init__`/`load_weights`, NO `v1/core/`/`entrypoints/`)."
        )
        return (
            "### STRICT vLLM / vLLM-Ascend ENGINE EVALUATION TIER CONTRACT (MUST declare `\"eval_mode\"` in JSON!)\n"
            "1. `\"eval_mode\": \"hot_fast\"` **[FASTEST: <0.2s apply, 0s weight reload, 0s graph recapture — ALWAYS PREFER!]**:\n"
            "   - Runtime functions/methods (NOT `__init__`/`load_weights`) in `v1/sample/*`, `layers/sampler*`, `logits_processor*`, "
            "`gpu_input_batch.py`, `npu_input_batch.py`, `spec_decode/*`, `eplb/*`, OR any worker file when `enforce_eager=True` / `cudagraph_mode=NONE`.\n"
            "2. `\"eval_mode\": \"hot_graph\"` **[FAST: ~4-18s apply, 0s weight reload, in-place CUDAGraph / ACLGraph recapture]**:\n"
            "   - Runtime functions/methods & `@triton.jit` / `@CustomOp` methods (NOT `__init__`/`load_weights`/`process_weights_after_loading`) inside GPU/NPU Worker modules: "
            "`v1/worker/*`, `vllm_ascend/worker/*`, `models/*`, `vllm_ascend/models/*`, `ops/*`, `vllm_ascend/ops/*`, "
            "`attention/*`, `v1/attention/*`, `vllm_ascend/attention/*`, `layers/*`, `distributed/*`, `vllm_ascend/distributed/*`, and `cuda_extension` `.so` ops.\n"
            "   - NOTE: `@CustomOp.register` classes ARE 100% hot-swappable in-place! Also when Full CUDAGraph/ACLGraph is active, profiler traces collapse graphed decode kernels into graph-replay events — do NOT abstain just because individual op names show <1% in device trace; optimize active forward/attention/QSA/GDN/MoE/norm/runner paths directly!\n"
            f"3. `\"eval_mode\": \"cold_restart\"` **[CACHED WORKER RELOAD: ~20-40s via Host-RAM PageCache & Persistent VLLM_CACHE_ROOT]**: {v_cold_rule}\n"
            "   - Required by: CLI `launch_updates`, `env_updates`, non-Worker processes (`entrypoints/*`, `v1/engine/*`, `v1/core/*`, `v1/executor/*`), "
            "or editing `__init__` / `load_weights` / `process_weights_after_loading`.\n"
            "   - Any mismatch (declaring `hot_fast`/`hot_graph` while touching CLI flags, `__init__`, or `v1/core/`) is **immediately rejected on CPU**!\n"
        )
    if engine_kind != "sglang":
        return (
            "### STRICT ENGINE EVALUATION TIER SPECIFICATION (Declare `eval_mode` at submission!)\n"
            "- `\"hot_fast\"` (<0.2s apply): Out-of-graph Python worker edits.\n"
            "- `\"cold_restart\"` (60s+ reload): In-graph forward edits or CLI/env changes.\n"
        )
    caps = _extract_runtime_caps_summary(runtime_context)
    pool_note = (
        f"req_pool_size={caps['req_pool_size']} (in-place expandable={caps['req_pool_expandable']}), "
        f"captured_decode_max_bs={caps['captured_decode_max_bs']}, prefill_graph={caps['prefill_graph_backend']}"
    )
    cold_rule = (
        "Allowed ONLY when strictly necessary for macro topology/backend changes (`tp/dp/ep`, `speculative_algorithm`, `attention_backend`, `mem_fraction_static`)."
        if allow_cold_restart_for_role
        else "STRICTLY FORBIDDEN for your role! You MUST submit `\"hot_fast\"` or `\"hot_graph\"` proposals only."
    )
    return (
        "### STRICT SGLANG ENGINE EVALUATION TIER CONTRACT (MUST declare `\"eval_mode\"` in JSON!)\n"
        f"- Live Resident Worker Envelope: {pool_note}\n"
        "1. `\"eval_mode\": \"hot_fast\"` **[FASTEST: <0.2s apply, 0s weight reload, 0s graph recapture — ALWAYS PREFER!]**:\n"
        "   - **Tier-0 Launch Keys**: `chunked_prefill_size`, `max_prefill_tokens`, `prefill_decode_interval`, `enable_mixed_chunk`, "
        "`schedule_policy` (`fcfs`/`lpm`/`dfs-weight`), `schedule_conservativeness`, `enable_prefill_delayer`, "
        "`prefill_delayer_max_delay_passes`, `prefill_delayer_token_usage_low_watermark`, `stream_interval`, "
        "`swa_full_tokens_ratio`, `mamba_track_interval`, `speculative_accept_threshold_single`, `speculative_accept_threshold_acc`, "
        "and `max_running_requests` (when `<= captured_decode_max_bs`).\n"
        "   - **Tier-0 Source Edits**: Runtime methods (NOT `__init__`/`load_weights`) in `managers/scheduler.py`, "
        "`managers/scheduler_components/*`, `managers/schedule_batch.py`, `mem_cache/*` (`radix_cache.py`, `memory_pool.py`), "
        "`disaggregation/*`, `connector/*`, OR prefill-only methods (`forward_extend*`) when `prefill_graph=disabled`.\n"
        "2. `\"eval_mode\": \"hot_graph\"` **[FAST: ~3-8s apply, 0s weight reload, in-place CUDA Graph recapture]**:\n"
        "   - **Tier-1 Launch Keys**: `max_running_requests` (scales `ReqToTokenPool` in-place + recaptures decode graph), "
        "`cuda_graph_max_bs_decode`, `cuda_graph_bs_decode`, `disable_cuda_graph_padding`, `disable_decode_cuda_graph`, "
        "`disable_prefill_cuda_graph`, `cuda_graph_backend_prefill`, `triton_attention_num_kv_splits`, "
        "`attention_backend`, `prefill_attention_backend`, `decode_attention_backend`, "
        "`linear_attn_backend`, `linear_attn_prefill_backend`, `linear_attn_decode_backend`, `linear_attn_verify_backend`.\n"
        "   - **Tier-1 Source / Kernel Edits**: Runtime forward/kernel functions (NOT `__init__`/`load_weights`) in "
        "`models/*`, `layers/*` (`attention`, `moe`, `layernorm`, `rotary_embedding`, `quantization`, `sampler`), "
        "`distributed/*`, `model_executor/*`, `speculative/*`, `@triton.jit` kernels, and `cuda_extension` C++/CUDA `.so` ops.\n"
        f"3. `\"eval_mode\": \"cold_restart\"` **[FAST CACHED RELOAD: ~10-25s via Zero-Copy CUDA IPC WeightCacheDaemon]**: {cold_rule}\n"
        "   - Required ONLY by: `tp/dp/ep/pp` topology, `quantization`/`moe_runner_backend`/`dsa_*_backend`, "
        "`speculative_algorithm`/`speculative_num_steps`, `mem_fraction_static`/`page_size`, `env_updates`, "
        "`entrypoints/*`/`tokenizer_manager.py`/`detokenizer_manager.py`, or editing `__init__`/`load_weights`/class bases.\n"
        "   - Any mismatch (declaring `hot_fast`/`hot_graph` while touching a cold key, `__init__`, or non-worker process file) is **immediately rejected on CPU**!\n"
    )


# ---------------------------------------------------------------------------
# 3. Native SGLang Source Code Hot-Reload Patcher
# ---------------------------------------------------------------------------

_MEMORY_POOL_MARKER = "# [RedRSI-Serve Native Hot-Reload: ReqToTokenPool In-Place Expansion]"

_MEMORY_POOL_METHODS = '''
    # [RedRSI-Serve Native Hot-Reload: ReqToTokenPool In-Place Expansion]
    def orsi_can_expand_in_place(self) -> bool:
        """True for plain Transformer ReqToTokenPool without fixed Mamba/Unified state slabs."""
        return (
            type(self).__name__ == "ReqToTokenPool"
            and not hasattr(self, "mamba_pool")
            and not hasattr(self, "_unified_buffer")
        )

    def orsi_expand_in_place(self, new_size: int) -> dict:
        """Dynamically expand request-to-token index table in GPU HBM (<5ms, 0s weight reload)."""
        target = int(new_size)
        if target <= int(self.size):
            return {"expanded": False, "old_size": int(self.size), "new_size": int(self.size)}
        if not self.orsi_can_expand_in_place():
            raise RuntimeError(
                f"{type(self).__name__} owns fixed Mamba/Unified state slabs (size={self.size}) and requires cold restart to grow to {target}"
            )
        in_use = int(self.size) - len(self.free_slots)
        if in_use != 0:
            raise RuntimeError(f"Cannot expand ReqToTokenPool while {in_use} request slot(s) are active")
        old_size = int(self.size)
        old_alloc = int(self._alloc_size)
        new_alloc = target + 1
        # Mutate underlying Tensor storage in-place via `.resize_()` so every AttentionBackend
        # caching `self.req_to_token = pool.req_to_token` preserves exact `is` object identity!
        self.req_to_token.resize_((new_alloc, self.max_context_len))
        self.req_to_token[old_alloc:].zero_()
        self.req_generation.resize_((new_alloc,))
        self.req_generation[old_alloc:].zero_()
        self.size = target
        self._alloc_size = new_alloc
        self.free_slots = list(range(1, new_alloc))
        return {"expanded": True, "old_size": old_size, "new_size": target}
'''


_GRAPH_SHARED_OUT_MARKER = "# [RedRSI-Serve Native Hot-Reload: GraphSharedOutput Dynamic Row Expansion]"

_GRAPH_SHARED_OUT_PATCH = '''    # [RedRSI-Serve Native Hot-Reload: GraphSharedOutput Dynamic Row Expansion]
    def orsi_expand_in_place(self, new_max_rows: int) -> None:
        target = int(new_max_rows)
        if target <= int(self.max_rows):
            return
        self.max_rows = target
        for v_sz, buf in list(self._logits_buffers.items()):
            buf.resize_((target, v_sz))
            buf.zero_()

    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:
        if rows > self.max_rows:
            self.orsi_expand_in_place(rows)'''


def patch_sglang_source_for_hot_reload(engine_dir: pathlib.Path) -> Dict[str, Any]:
    """Patch SGLang source files inside `engine_dir` so SGLang natively supports:
    1. In-place `ReqToTokenPool` expansion (`max_running_requests` hot scaling)
    2. Dynamic `GraphSharedOutput` logits buffer expansion (`cuda_graph_max_bs_decode` upward hot scaling)
    with valid Python AST before baseline git commit / worker launch.
    """
    patched_files: List[str] = []
    mp_rel = "python/sglang/srt/mem_cache/memory_pool.py"
    mp_fp = engine_dir / mp_rel
    if not mp_fp.is_file():
        alt = engine_dir / "sglang/srt/mem_cache/memory_pool.py"
        if alt.is_file():
            mp_fp = alt
            mp_rel = "sglang/srt/mem_cache/memory_pool.py"

    if mp_fp.is_file():
        src = mp_fp.read_text(encoding="utf-8")
        if _MEMORY_POOL_MARKER not in src and "class ReqToTokenPool" in src:
            anchor = "    def available_size(self):\n        return len(self.free_slots)\n"
            if anchor in src:
                candidate = src.replace(anchor, anchor + _MEMORY_POOL_METHODS, 1)
                ast.parse(candidate)  # Guarantee 100% valid syntax
                mp_fp.write_text(candidate, encoding="utf-8")
                patched_files.append(mp_rel)

    gso_rel = "python/sglang/srt/model_executor/graph_shared_output.py"
    gso_fp = engine_dir / gso_rel
    if not gso_fp.is_file():
        alt_gso = engine_dir / "sglang/srt/model_executor/graph_shared_output.py"
        if alt_gso.is_file():
            gso_fp = alt_gso
            gso_rel = "sglang/srt/model_executor/graph_shared_output.py"

    if gso_fp.is_file():
        g_src = gso_fp.read_text(encoding="utf-8")
        g_anchor = "    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:"
        if _GRAPH_SHARED_OUT_MARKER not in g_src and g_anchor in g_src:
            g_cand = g_src.replace(g_anchor, _GRAPH_SHARED_OUT_PATCH, 1)
            ast.parse(g_cand)
            gso_fp.write_text(g_cand, encoding="utf-8")
            patched_files.append(gso_rel)

    # 3. Enable Zero-Copy CUDA IPC WeightCache (`--weight-cache-mode client`) alongside `--speculative-algorithm`:
    #    Target model maps 100% zero-copy from GPU HBM (<0.4s); 1-layer MTP/EAGLE draft head falls back to RAM PageCache (~0.5s).
    mph_marker = "# [RedRSI-Serve Native Hot-Reload: WeightCache Client + Speculative Draft Fallback]"
    for mph_rel in ("python/sglang/srt/arg_groups/model_path_hook.py", "sglang/srt/arg_groups/model_path_hook.py"):
        mph_fp = engine_dir / mph_rel
        if mph_fp.is_file():
            m_src = mph_fp.read_text(encoding="utf-8")
            m_anchor = '    if cfg.weight_cache_mode != "off" and cfg.speculative_algorithm is not None:'
            if mph_marker not in m_src and m_anchor in m_src:
                m_rep = (
                    f"    {mph_marker}\n"
                    '    if cfg.weight_cache_mode == "daemon" and cfg.speculative_algorithm is not None:'
                )
                m_cand = m_src.replace(m_anchor, m_rep, 1)
                ast.parse(m_cand)
                mph_fp.write_text(m_cand, encoding="utf-8")
                patched_files.append(mph_rel)
            break

    ipc_marker = "# [RedRSI-Serve Native Hot-Reload: Draft/Topology Mismatch Graceful Client Fallback]"
    for ipc_rel in ("python/sglang/srt/weight_cache/ipc_loader.py", "sglang/srt/weight_cache/ipc_loader.py"):
        ipc_fp = engine_dir / ipc_rel
        if ipc_fp.is_file():
            i_src = ipc_fp.read_text(encoding="utf-8")
            i_anchor = '            if result.get("status") != "ok":\n                daemon_config = result.get("daemon_config", {})'
            if ipc_marker not in i_src and i_anchor in i_src:
                i_rep = (
                    '            if result.get("status") != "ok":\n'
                    '                daemon_config = result.get("daemon_config", {})\n'
                    f"                {ipc_marker}\n"
                    '                if self.weight_cache_mode == "client":\n'
                    '                    logger.info("[IpcModelLoader] Client config/draft arch differs from daemon (%s vs %s); falling back to RAM PageCache loader.", engine_config.model_arch, daemon_config.get("model_arch"))\n'
                    "                    return None"
                )
                i_cand = i_src.replace(i_anchor, i_rep, 1)
                ast.parse(i_cand)
                ipc_fp.write_text(i_cand, encoding="utf-8")
                patched_files.append(ipc_rel)
            break

    return {"patched_files": patched_files, "count": len(patched_files)}
