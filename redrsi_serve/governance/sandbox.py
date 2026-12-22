"""Zero-Trust Modification Sandbox, Role Write-ACLs, and Model/Engine Graph Introspector."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import io
import json
import os
import pathlib
import re
import subprocess
import tempfile
import tokenize
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from redrsi_serve.engine_taxonomy import SGLANG_ALL_HOT_KEYS
from redrsi_serve.governance.contracts import PatchRequest


# ---------------------------------------------------------------------------
# Engine-Agnostic Role Write-ACLs (Works across SGLang, vLLM, vLLM-Ascend, etc.)
# ---------------------------------------------------------------------------

FROZEN_CORE_PATTERNS: Tuple[str, ...] = (
    "*benchmark*",
    "*eval*",
    "*http_server.py",
    "*api_server.py",
    "*serving_chat.py",
    "*serving_completion.py",
    "*tokenizer_manager.py",
    "*detokenizer*",
    "*metrics*.py",
    "*auth*.py",
)

IMMUTABLE_LAUNCH_KEYS = frozenset({
    "model_path",
    "model",
    "served_model_name",
    "tokenizer_path",
    "tokenizer",
    "trust_remote_code",
    "host",
    "port",
    "api_key",
    "admin_api_key",
    "quantization",
    "dtype",
    "load_format",
    "kv_cache_dtype",
    "context_length",
    "max_model_len",
    "json_model_override_args",
    "hf_overrides",
    "model_loader_extra_config",
    "chat_template",
    "default_chat_template_kwargs",
    "mm_processor_kwargs",
    "limit_mm_per_prompt",
    "rope_scaling",
    "rope_theta",
    "nnodes",
    "node_rank",
    "dist_init_addr",
    "disaggregation_transfer_backend",
    "disaggregation_bootstrap_port",
    "disaggregation_ib_device",
    "disagg_decode_urls",
    "language_only",
    "log_level",
    "random_seed",
    "seed",
})

HOT_RESIDENT_KEY_NAMES = SGLANG_ALL_HOT_KEYS

ROLE_WRITE_ACLS: Dict[str, Dict[str, Any]] = {
    "schedule": {
        "label": "批处理流控、分块 Prefill 与 KV/Radix 状态池专家",
        "allow_cuda_ext": False,
        "cli_key_regex": (
            r"(prefill|chunk|max_running|max_queued|max_num_seqs|max_num_batched|conservativeness|"
            r"delayer|priority|recv_interval|free_slots|"
            r"radix|prefix_caching|async_sched|padding|speculative|swa_full|swa_bounded|mamba_track|"
            r"stream_interval|schedule|scheduler_steps|continuous_decode|mixed_chunk|"
            r"single_batch_overlap|two_batch_overlap|sampling_backend|cudagraph_gc|num_lookahead|draft)"
        ),
        "allowed_file_globs": [
            "*managers/*sched*.py",
            "*/managers/*sched*.py",
            "**/managers/*sched*.py",
            "**/managers/*batch*.py",
            "**/mem_cache/**/*.py",
            "**/mem_cache/*.py",
            "**/speculative/*.py",
            "**/spec_decode/*.py",
            "**/core/sched/**/*.py",
            "**/core/sched/*.py",
            "**/v1/core/**/*.py",
            "**/worker/*step*.py",
        ],
    },
    "pd_kv_transport": {
        "label": "PD 分离传输、Mooncake/RDMA 与请求流水线专家",
        "allow_cuda_ext": True,
        "cli_key_regex": (
            r"(transfer|mooncake|nixl|disagg|bootstrap|ipc|zmq|stream_interval|overlap|async_sched)"
        ),
        "allowed_file_globs": [
            "**/disaggregation/**/*.py",
            "**/disaggregation/*.py",
            "**/distributed/kv_transfer/**/*.py",
            "**/connector/**/*.py",
            "**/managers/io_struct*.py",
            "**/managers/multi_tokenizer*.py",
            "**/managers/template*.py",
        ],
    },
    "spec_graph": {
        "label": "投机采样 MTP/EAGLE/DFLY 与静态图捕获/编译专家",
        "allow_cuda_ext": True,
        "cli_key_regex": (
            r"(speculative|draft|num_lookahead|ngram|eagle|mtp|dfly|dspark|graph|cudagraph|"
            r"aclgraph|npugraph|compile|compilation_config|additional_config|inductor|piecewise|padding)"
        ),
        "allowed_file_globs": [
            "**/speculative/**/*.py",
            "**/speculative/*.py",
            "**/spec_decode/**/*.py",
            "**/spec_decode/*.py",
            "**/compilation/**/*.py",
            "**/compilation/*.py",
            "**/model_executor/*graph*.py",
            "**/model_executor/model_runner_components/*.py",
            "**/model_executor/piecewise*.py",
            "**/*graph_runner*.py",
            "**/*cudagraph*.py",
            "**/*aclgraph*.py",
            "**/*npugraph*.py",
            "**/sglang_kunlun/hooks/model_executor/**/*.py",
        ],
    },
    "comm_compile": {
        "label": "分布式通信、TP/EP/DP 与对称多播融合专家",
        "allow_cuda_ext": True,
        "cli_key_regex": (
            r"(^tp_size$|tensor_parallel|^pp_size$|pipeline_parallel|^ep$|^ep_size$|expert_parallel|^dp_size$|data_parallel|"
            r"dp_attention|attn_dp|dp_lm_head|local_control_broadcast|custom_all_reduce|disaggregation_mode|"
            r"all_reduce|allreduce|nccl|hccl|rccl|nvls|symm_mem|compile|graph|"
            r"mem_fraction|gpu_memory_utilization|npu_memory|a2a|deepep|overlap|multistream|mc2|flashcomm|additional_config|engram_config)"
        ),
        "allowed_file_globs": [
            "**/distributed/*.py",
            "**/distributed/**/*.py",
            "**/layers/communication/*.py",
            "**/layers/communication/**/*.py",
            "**/layers/communicator*.py",
            "**/kernels/ops/communication/*.py",
            "**/kernels/ops/communication/**/*.py",
            "**/compilation/*.py",
            "**/compilation/**/*.py",
            "**/*comm_fusion*.py",
            "**/*all_reduce*.py",
            "**/*a2a*.py",
            "**/*deepep*.py",
            "**/*graph_runner*.py",
            "**/*cudagraph*.py",
            "**/*aclgraph*.py",
            "**/*npugraph*.py",
            "**/sglang_kunlun/distributed/**/*.py",
            "**/sglang_kunlun/distributed/*.py",
            "**/sglang_kunlun/hooks/distributed/**/*.py",
        ],
    },
    "model_layer": {
        "label": "模型主干组装、跨层元数据复用与采样层专家",
        "allow_cuda_ext": True,
        "cli_key_regex": (
            r"(backend|gemm|attention|moe|mamba|topk|logits|sampler|speculative|"
            r"triton|flashinfer|cutlass|deepgemm|acl|ascend)"
        ),
        "allowed_file_globs": [
            "**/models/*.py",
            "**/models/**/*.py",
            "**/speculative/*.py",
            "**/spec_decode/*.py",
            "**/layers/sampler*.py",
            "**/sample/*.py",
            "**/v1/sample/*.py",
            "**/layers/logits_processor*.py",
            "**/layers/vocab_parallel*.py",
            "**/model_executor/forward_batch*.py",
            "**/model_executor/*model_runner*.py",
            "**/worker/*model_runner*.py",
            "**/sglang_kunlun/models/**/*.py",
            "**/sglang_kunlun/hooks/models/**/*.py",
            "**/sglang_kunlun/layers/sampler*.py",
            "**/sglang_kunlun/hooks/layers/sampler*.py",
        ],
    },
    "kernel_attn": {
        "label": "Attention / MLA / 稀疏 DSA / 线性 KDA 与 RoPE 算子专家",
        "allow_cuda_ext": True,
        "cli_key_regex": r"(attention_backend|decode_attention_backend|prefill_attention_backend|linear_attn|mamba_backend|dsa_|nsa_|qsa_|sampling_backend)",
        "allowed_file_globs": [
            "**/kernels/ops/attention/**/*.py",
            "**/kernels/ops/attention/*.py",
            "**/layers/attention/**/*.py",
            "**/layers/attention/*.py",
            "**/layers/mamba/**/*.py",
            "**/layers/mamba/*.py",
            "**/attention/**/*.py",
            "**/attention/*.py",
            "**/ops/*attn*.py",
            "**/ops/*mla*.py",
            "**/ops/*kda*.py",
            "**/ops/*fla*.py",
            "**/ops/*rotary*.py",
            "**/*rotary_embedding*.py",
            "**/sglang_kunlun/kernels/**/*.py",
            "**/sglang_kunlun/kernels/*.py",
            "**/sglang_kunlun/hooks/layers/attention/**/*.py",
            "**/sglang_kunlun/layers/attention/**/*.py",
            "**/hardware_backend/xpu/**/*.py",
        ],
    },
    "kernel_moe": {
        "label": "MoE 门控路由、分组 GEMM 与 FP4/FP8/INT4 矩阵算子专家",
        "allow_cuda_ext": True,
        "cli_key_regex": r"(moe_runner_backend|moe_a2a_backend|bf16_gemm_backend|fp8_gemm_backend|ep_num_redundant|deep_gemm|humming|marlin)",
        "allowed_file_globs": [
            "**/kernels/ops/moe/**/*.py",
            "**/kernels/ops/moe/*.py",
            "**/kernels/ops/gemm/**/*.py",
            "**/kernels/ops/gemm/*.py",
            "**/layers/moe/**/*.py",
            "**/layers/moe/*.py",
            "**/fused_moe/**/*.py",
            "**/fused_moe/*.py",
            "**/layers/linear*.py",
            "**/layers/quantization/compressed_tensors/**/*.py",
            "**/layers/quantization/*moe*.py",
            "**/layers/quantization/*fp4*.py",
            "**/layers/quantization/*fp8*.py",
            "**/ops/*moe*.py",
            "**/ops/*topk*.py",
            "**/ops/*gemm*.py",
            "**/sglang_kunlun/kernels/**/*.py",
            "**/sglang_kunlun/kernels/*.py",
            "**/sglang_kunlun/hooks/layers/moe/**/*.py",
            "**/sglang_kunlun/hooks/layers/quantization/**/*.py",
            "**/sglang_kunlun/hooks/layers/linear*.py",
        ],
    },
    "kernel_norm": {
        "label": "Norm / 激活 / 残差连接融合与访存压榨专家",
        "allow_cuda_ext": True,
        "cli_key_regex": r"$^",
        "allowed_file_globs": [
            "**/kernels/ops/layernorm/**/*.py",
            "**/kernels/ops/layernorm/*.py",
            "**/kernels/ops/elementwise/**/*.py",
            "**/kernels/ops/elementwise/*.py",
            "**/kernels/ops/embeddings/**/*.py",
            "**/kernels/ops/embeddings/*.py",
            "**/kernels/ops/*/*.py",
            "**/layers/layernorm*.py",
            "**/layers/activation*.py",
            "**/layers/quantization/**/*.py",
            "**/layers/quantization/*.py",
            "**/layers/*hc*.py",
            "**/layers/*hyperconnection*.py",
            "**/layers/*engram*.py",
            "**/ops/*norm*.py",
            "**/ops/*act*.py",
        ],
    },
    "global_coordinator": {
        "label": "全局跨层保底与动态集群调度总控专家",
        "allow_cuda_ext": True,
        "cli_key_regex": r".+",
        "allowed_file_globs": [
            "**/*.py",
            "*.py",
        ],
    },
}


def allowed_launch_keys_for_role(
    role: str,
    cli_schema: Optional[Dict[str, Dict[str, Any]]] = None,
    weight_resident_only: bool = False,
    engine_internal_only: bool = False,
) -> List[str]:
    """Dynamically compute valid launch flags for `role` from the live engine `--help` schema."""
    if engine_internal_only:
        return []
    acl = ROLE_WRITE_ACLS.get(role)
    if not acl:
        return []
    forbidden_env = {
        x.strip().replace("-", "_")
        for x in os.environ.get("ORSI_FORBIDDEN_LAUNCH_KEYS", "").split(",")
        if x.strip()
    }
    blocked_keys = IMMUTABLE_LAUNCH_KEYS | forbidden_env
    pat = re.compile(str(acl.get("cli_key_regex") or r"$^"))
    if cli_schema:
        keys = sorted(
            k for k in cli_schema
            if k not in blocked_keys and pat.search(k)
        )
    else:
        # Fallback when `cli_schema` was not provided (e.g. offline unit test)
        fallback_pool = (
            "chunked_prefill_size", "max_prefill_tokens", "disable_cuda_graph_padding",
            "schedule_conservativeness", "max_running_requests", "max_num_seqs",
            "max_num_batched_tokens", "enable_prefix_caching", "disable_radix_cache",
            "async_scheduling", "speculative_algorithm", "speculative_config",
            "speculative_num_steps", "speculative_num_draft_tokens", "speculative_dfly_block_size",
            "ep_size", "enable_expert_parallel", "dp_size", "enable_nccl_nvls",
            "enable_symm_mem", "flashinfer_allreduce_fusion_backend", "enable_torch_compile",
            "torch_compile_max_bs", "mem_fraction_static", "gpu_memory_utilization",
            "cuda_graph_max_bs", "cuda_graph_max_bs_decode", "enable_npugraph_ex",
            "attention_backend", "decode_attention_backend", "prefill_attention_backend",
            "moe_runner_backend", "bf16_gemm_backend", "mamba_backend",
            "dsa_topk_backend", "dsa_paged_mqa_logits_backend",
        )
        keys = sorted(k for k in fallback_pool if k not in blocked_keys and pat.search(k))
    if role == "kernel_norm":
        return [k for k in keys if k in HOT_RESIDENT_KEY_NAMES]
    if weight_resident_only:
        return [k for k in keys if k in HOT_RESIDENT_KEY_NAMES]
    return keys


_FOREIGN_VENDOR_TOKENS: Dict[str, Tuple[str, ...]] = {
    "nvidia": ("rocm", "_hip", "aiter", "npu", "ascend", "mindie", "modelslim", "xpu", "musa"),
    "ascend": ("rocm", "_hip", "aiter", "trtllm", "flashinfer", "cutlass", "xpu", "musa"),
    "rocm": ("npu", "ascend", "mindie", "modelslim", "trtllm", "xpu", "musa"),
    # PPU-ZW810E runs SGLang through a CUDA-compat layer (torch.cuda + flashinfer +
    # cutlass + deep_gemm are all valid), so only truly foreign vendor tokens are
    # excluded.  `xpu`/`torch.xpu` here refers to Intel-style XPU, not PPU, and is
    # dead code on PPU nodes -> filtered.
    "ppu": ("rocm", "_hip", "aiter", "npu", "ascend", "mindie", "modelslim", "musa"),
    # Kunlunxin XPU (`P800` via `sglang-kunlun` + `torch_xmlir` + `BKCL`): exclude
    # non-Kunlun vendor directories while keeping `xpu` and `sglang_kunlun` editable.
    "kunlun": ("rocm", "_hip", "aiter", "npu", "ascend", "mindie", "modelslim", "trtllm", "flashinfer", "cutlass", "musa"),
}


def is_foreign_or_unused_file(
    rel_path: str,
    vendor: str = "",
    language_only: bool = True,
) -> bool:
    """Exclude dead files belonging to foreign accelerator vendors or unused multimodal encoders."""
    low = rel_path.lower().replace("\\", "/")
    v = (vendor or "").lower().strip()
    for bad in _FOREIGN_VENDOR_TOKENS.get(v, ()):
        if bad in low:
            return True
    if language_only and any(vt in low for vt in ("_vl.py", "/vision", "vision_", "mm_schedule")):
        return True
    return False


def _glob_matches(rel_path: str, pattern: str) -> bool:
    rel = rel_path.strip().lstrip("/")
    if fnmatch.fnmatch(rel, pattern):
        return True
    if "**/" in pattern:
        collapsed = pattern.replace("**/", "")
        if fnmatch.fnmatch(rel, collapsed) or fnmatch.fnmatch(rel, "*/" + collapsed):
            return True
        parts = pattern.split("**/", 1)
        prefix, suffix = parts[0], parts[1]
        if (not prefix or rel.startswith(prefix)) and (
            fnmatch.fnmatch(rel[len(prefix):], suffix)
            or fnmatch.fnmatch(rel[len(prefix):], "*/" + suffix)
            or ("/" not in suffix and fnmatch.fnmatch(pathlib.Path(rel).name, suffix))
        ):
            return True
    return False


def classify_file_to_role(rel_path: str) -> Optional[str]:
    """Map an engine relative file path to its owning specialist role, if any."""
    rel = rel_path.strip().lstrip("/")
    for fpat in FROZEN_CORE_PATTERNS:
        if fnmatch.fnmatch(rel, fpat) or fnmatch.fnmatch(pathlib.Path(rel).name, fpat):
            return None
    # Check most specific specialist roles first, then model_layer, then global_coordinator fallback
    for r in (
        "kernel_attn",
        "kernel_moe",
        "kernel_norm",
        "pd_kv_transport",
        "comm_compile",
        "spec_graph",
        "schedule",
        "model_layer",
    ):
        if any(_glob_matches(rel, g) for g in ROLE_WRITE_ACLS[r]["allowed_file_globs"]):
            return r
    return "global_coordinator"


# ---------------------------------------------------------------------------
# Universal Model-Graph & Engine Source Introspector (Zero Hardcoded Filenames!)
# ---------------------------------------------------------------------------

def introspect_model_and_engine(
    model_dir: pathlib.Path,
    engine_dir: pathlib.Path,
    vendor: str = "",
    language_only: bool = True,
) -> Dict[str, Any]:
    """Automatically trace the target model's Python implementation & live imported operator files in ANY engine."""
    cfg_file = model_dir / "config.json"
    cfg: Dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    raw_archs = list(cfg.get("architectures") or []) + list(tcfg.get("architectures") or [])
    archs: List[str] = list(dict.fromkeys(str(x) for x in raw_archs if x))
    model_type = str(tcfg.get("model_type") or cfg.get("model_type") or "").strip()
    quant_cfg = cfg.get("quantization_config") or tcfg.get("quantization_config") or {}
    quant_method = str(quant_cfg.get("format") or quant_cfg.get("quant_method") or quant_cfg.get("quant_algo") or "unquantized_bf16_or_fp16")

    spec_cfg_hints = {
        k: v
        for d_src in (cfg, tcfg)
        if isinstance(d_src, dict)
        for k, v in d_src.items()
        if any(tok in str(k).lower() for tok in ("mtp", "nextn", "draft", "eagle", "dfly", "dspark", "speculat"))
        and isinstance(v, (int, float, str, bool, list, dict))
    }
    weight_bytes = 0
    if model_dir.is_dir():
        for wfp in model_dir.glob("*.safetensors"):
            try:
                weight_bytes += wfp.stat().st_size
            except OSError:
                pass
    arch_summary = {
        "architectures": archs,
        "model_type": model_type,
        "quant_method": quant_method,
        "torch_dtype": str(tcfg.get("torch_dtype") or tcfg.get("dtype") or cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"),
        "num_hidden_layers": tcfg.get("num_hidden_layers"),
        "hidden_size": tcfg.get("hidden_size"),
        "num_attention_heads": tcfg.get("num_attention_heads"),
        "num_key_value_heads": tcfg.get("num_key_value_heads"),
        "kv_lora_rank": tcfg.get("kv_lora_rank"),
        "n_routed_experts": tcfg.get("n_routed_experts") or tcfg.get("num_local_experts") or tcfg.get("num_experts") or 0,
        "num_experts_per_tok": tcfg.get("num_experts_per_tok") or tcfg.get("num_experts_per_token") or tcfg.get("moe_topk") or 0,
        "moe_intermediate_size": tcfg.get("moe_intermediate_size"),
        "model_weight_gb": round(weight_bytes / (1024 ** 3), 1) if weight_bytes else 0.0,
        "bundled_speculative_config": spec_cfg_hints,
    }

    if not engine_dir.is_dir():
        return {"arch_summary": arch_summary, "role_files": {}, "imported_symbols": {}}

    # Locate Python package roots inside `engine_dir` (supports `python/sglang`, `vllm`, `vllm_ascend`, `rtp_llm`, etc.)
    pkg_roots: List[pathlib.Path] = [engine_dir]
    if (engine_dir / "python").is_dir():
        pkg_roots.insert(0, engine_dir / "python")

    def _module_to_rel_file(mod_str: str) -> Optional[str]:
        rel_cand = mod_str.replace(".", "/") + ".py"
        for root in pkg_roots:
            fp = root / rel_cand
            if fp.is_file():
                return str(fp.relative_to(engine_dir))
            init_fp = root / mod_str.replace(".", "/") / "__init__.py"
            if init_fp.is_file():
                return str(init_fp.relative_to(engine_dir))
        return None

    # 1. Find exact model implementation file(s) matching `architectures` or `model_type`
    entry_model_files: List[str] = []
    model_candidates = list(engine_dir.glob("**/models/*.py")) + list(engine_dir.glob("**/models/**/*.py"))
    for fp in sorted(model_candidates):
        if fp.name == "__init__.py":
            continue
        rel_fp = str(fp.relative_to(engine_dir))
        if is_foreign_or_unused_file(rel_fp, vendor=vendor, language_only=language_only):
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        matched = any(f"class {arch}" in txt for arch in archs)
        if not matched and model_type:
            norm_mt = model_type.lower().replace("-", "_")
            if fp.stem.lower() == norm_mt:
                matched = True
        if matched:
            if rel_fp not in entry_model_files:
                entry_model_files.append(rel_fp)
            # Include sibling speculative/draft variants sharing the model stem (`*_mtp.py`, `*_eagle.py`, `*_dfly.py`), excluding foreign/VL files
            for sib in sorted(fp.parent.glob(f"{fp.stem}_*.py")):
                srel = str(sib.relative_to(engine_dir))
                if not is_foreign_or_unused_file(srel, vendor=vendor, language_only=language_only) and srel not in entry_model_files:
                    entry_model_files.append(srel)

    # 2. Trace 2-hop AST imports from the active model file(s) to discover REAL executed op files & symbols!
    imported_symbols: Dict[str, Set[str]] = {}
    discovered_by_role: Dict[str, List[str]] = {r: [] for r in ROLE_WRITE_ACLS}

    def _record_role_file(rel: str) -> None:
        if is_foreign_or_unused_file(rel, vendor=vendor, language_only=language_only):
            return
        r = classify_file_to_role(rel)
        if r and rel not in discovered_by_role[r]:
            discovered_by_role[r].append(rel)

    frontier: List[str] = list(entry_model_files)
    visited: Set[str] = set()
    for hop in range(2):
        next_frontier: List[str] = []
        for rel in frontier:
            if rel in visited or is_foreign_or_unused_file(rel, vendor=vendor, language_only=language_only):
                continue
            visited.add(rel)
            _record_role_file(rel)
            fp = engine_dir / rel
            if not fp.is_file():
                continue
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"), filename=rel)
            except SyntaxError:
                continue

            # Compute dotted package prefix for relative imports
            rel_for_pkg = rel[len("python/"):] if rel.startswith("python/") else rel
            pkg_parts = rel_for_pkg[:-3].split("/")[:-1] if rel_for_pkg.endswith(".py") else []

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    base_mod = node.module or ""
                    if node.level and node.level > 0:
                        up = max(0, len(pkg_parts) - (node.level - 1))
                        prefix = ".".join(pkg_parts[:up])
                        full_mod = f"{prefix}.{base_mod}".strip(".") if base_mod else prefix
                    else:
                        full_mod = base_mod
                    if not full_mod:
                        continue
                    target_rel = _module_to_rel_file(full_mod)
                    if target_rel and not target_rel.endswith("__init__.py") and not is_foreign_or_unused_file(target_rel, vendor=vendor, language_only=language_only):
                        for alias in node.names:
                            if alias.name != "*":
                                imported_symbols.setdefault(target_rel, set()).add(alias.name)
                        _record_role_file(target_rel)
                        if hop == 0 and target_rel not in visited:
                            next_frontier.append(target_rel)
                    else:
                        # Handle `from pkg.subpkg import submodule`
                        for alias in node.names:
                            sub_rel = _module_to_rel_file(f"{full_mod}.{alias.name}")
                            if sub_rel and not sub_rel.endswith("__init__.py") and not is_foreign_or_unused_file(sub_rel, vendor=vendor, language_only=language_only):
                                _record_role_file(sub_rel)
                                if hop == 0 and sub_rel not in visited:
                                    next_frontier.append(sub_rel)
        frontier = next_frontier

    # 3. Discover active engine-level schedule, comm/graph, and sampler files (universal across engines)
    generic_role_seeds = {
        "schedule": ("scheduler.py", "schedule_batch.py", "gpu_model_runner.py", "npu_model_runner.py"),
        "comm_compile": ("communication_op.py", "parallel_state.py", "cuda_graph_runner.py", "aclgraph_runner.py", "flashinfer_comm_fusion.py"),
        "model_layer": ("sampler.py", "logits_processor.py", "forward_batch_info.py"),
    }
    all_py_files = [
        p for p in engine_dir.rglob("*.py")
        if p.name != "__init__.py"
        and "test" not in p.parts
        and "tests" not in p.parts
        and "benchmark" not in p.name
        and not is_foreign_or_unused_file(str(p.relative_to(engine_dir)), vendor=vendor, language_only=language_only)
    ]
    by_name: Dict[str, List[str]] = {}
    for p in all_py_files:
        by_name.setdefault(p.name, []).append(str(p.relative_to(engine_dir)))

    for role_k, fnames in generic_role_seeds.items():
        for fn in fnames:
            for rel in sorted(by_name.get(fn, []))[:2]:
                if classify_file_to_role(rel) == role_k and rel not in discovered_by_role[role_k]:
                    discovered_by_role[role_k].append(rel)

    # If model has zero routed experts (Dense model), avoid feeding MoE files blindly unless imported
    is_dense = int(arch_summary.get("n_routed_experts") or 0) == 0
    for role_k in ROLE_WRITE_ACLS:
        if not discovered_by_role[role_k] and not (role_k == "kernel_moe" and is_dense):
            for p in sorted(all_py_files):
                rel = str(p.relative_to(engine_dir))
                if classify_file_to_role(rel) == role_k:
                    discovered_by_role[role_k].append(rel)
                    if len(discovered_by_role[role_k]) >= 5:
                        break

    draft_entry_files = [
        f for f in entry_model_files
        if any(tok in pathlib.Path(f).stem.lower() for tok in ("mtp", "nextn", "draft", "eagle", "dfly"))
    ]
    arch_summary["bundled_draft_model_files"] = draft_entry_files
    for df in draft_entry_files:
        if df not in discovered_by_role["spec_graph"]:
            discovered_by_role["spec_graph"].insert(0, df)

    return {
        "arch_summary": arch_summary,
        "entry_model_files": entry_model_files,
        "role_files": {k: v[:8] for k, v in discovered_by_role.items()},
        "imported_symbols": {k: sorted(v) for k, v in imported_symbols.items()},
    }


# ---------------------------------------------------------------------------
# Source-only patch quality gate. Public API: init_code_check and check_code.
# Python uses the standard library. For C/C++ and CUDA install "pip install
# lizard" in the controller environment. No compiler or engine imports needed.
# ---------------------------------------------------------------------------

_DEFAULT_LIMITS = {
    "files_changed": 3,
    "churn": 200,
    "net_growth": 100,
    "functions_changed": 5,
    "new_functions": 3,
    "complexity_increase": 5,
    "new_function_complexity": 15,
    "new_function_nloc": 100,
    "token_increase": 300,
    "new_function_parameters": 8,
}
_limits = _DEFAULT_LIMITS


def init_code_check(thresholds: Optional[Dict[str, int]] = None) -> None:
    """Set inclusive ceilings for subsequent file checks and CPU preflights.

    Supply a subset of _DEFAULT_LIMITS, e.g. {"churn": 80, "new_functions": 0}.
    Omitted keys return to their defaults. Call without arguments to reset.
    Validate before publishing a new mapping so concurrent evaluators always
    see one complete configuration and a bad update leaves the last one intact.
    """
    global _limits
    if thresholds is not None and not isinstance(thresholds, dict):
        raise TypeError("thresholds must be a dictionary of metric names to integer limits")
    updated = _DEFAULT_LIMITS.copy()
    for key, limit in (thresholds or {}).items():
        if key not in updated or type(limit) is not int or limit < 0:
            raise ValueError(f"Unknown metric or invalid nonnegative integer limit: {key}={limit!r}")
        updated[key] = limit
    _limits = updated


class _Function(NamedTuple):
    """Source span and structural counters for comparing one function across revisions."""

    text: str
    complexity: int
    tokens: int
    nloc: int
    parameters: int


def _python_functions(source: str) -> Dict[str, _Function]:
    """Measure Python functions by lexical scope, including methods and async defs.

    Count one path plus branches, loop decisions, exception handlers, Boolean
    short-circuits and comprehension clauses. A nested definition is measured
    separately. Token and line counts exclude whitespace and comments.
    """
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    tokens = [0] * (len(lines) + 1)
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                            tokenize.DEDENT, tokenize.ENDMARKER):
            tokens[tok.start[0]] += 1

    functions = {}
    scopes = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    pending = [("", tree)]
    occurrences = {}
    while pending:
        name, scope = pending.pop()
        complexity = 1
        nodes = list(ast.iter_child_nodes(scope))
        while nodes:
            node = nodes.pop()
            if isinstance(node, scopes):
                # Preserve repeated definitions such as property accessors and
                # typing overloads instead of allowing one to hide another.
                key = f"{name}.{node.name}"
                occurrences[key] = occurrences.get(key, 0) + 1
                pending.append((f"{key}#{occurrences[key]}", node))
                continue
            if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += len(node.values) - 1
            elif isinstance(node, ast.comprehension):
                complexity += 1 + len(node.ifs)
            elif isinstance(node, getattr(ast, "match_case", ())):
                complexity += 1
            nodes.extend(ast.iter_child_nodes(node))
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = scope.args
            params = len(args.posonlyargs) + len(args.args) + len(args.kwonlyargs)
            params += int(args.vararg is not None) + int(args.kwarg is not None)
            start = min([scope.lineno] + [d.lineno for d in scope.decorator_list]) - 1
            end = scope.end_lineno
            counts = tokens[start + 1:end + 1]
            functions[name] = _Function("".join(lines[start:end]), complexity, sum(counts),
                                        sum(bool(n) for n in counts), params)
    return functions


def _functions(path: str, source: str) -> Dict[str, _Function]:
    """Extract comparable function records without executing candidate code.

    Lizard's C++ reader also handles ordinary CUDA/HIP kernels. Use the full
    signature to distinguish overloads. Unsupported files still count toward
    all file and line budgets. Never silently skip a missing native analyzer.
    """
    suffix = pathlib.Path(path).suffix.lower()
    if suffix in (".py", ".pyi"):
        return _python_functions(source)
    if suffix not in (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".hip"):
        return {}
    try:
        import lizard
    except ImportError as exc:
        raise ValueError("Native source checks require 'python -m pip install lizard'") from exc
    lines = source.splitlines(keepends=True)
    functions = {}
    for fn in lizard.analyze_file.analyze_source_code("source.cpp", source).function_list:
        name = fn.long_name
        while name in functions:
            name += "#"
        functions[name] = _Function("".join(lines[fn.start_line - 1:fn.end_line]),
                                    fn.cyclomatic_complexity, fn.token_count, fn.nloc, fn.parameter_count)
    return functions


def _measure_changes(changes: Dict[str, Tuple[str, str]]) -> Dict[str, Any]:
    """Score final before/after pairs against one immutable snapshot of the limits.

    Count each changed, added or deleted function once. Use per-function maxima
    so simplification elsewhere cannot offset a local regression. New functions
    have their own complexity cap and start with a zero token baseline.
    """
    limits = _limits
    values = dict.fromkeys(limits, 0)
    for path, (before, after) in changes.items():
        if before == after:
            continue
        values["files_changed"] += 1
        old_lines, new_lines = before.splitlines(True), after.splitlines(True)
        values["net_growth"] += len(new_lines) - len(old_lines)
        # Drop identical edges first. Repeated lines in large generated files
        # otherwise make even a one-line edit expensive for SequenceMatcher.
        start = 0
        while start < min(len(old_lines), len(new_lines)) and old_lines[start] == new_lines[start]:
            start += 1
        while min(len(old_lines), len(new_lines)) > start and old_lines[-1] == new_lines[-1]:
            old_lines.pop()
            new_lines.pop()
        diff = difflib.SequenceMatcher(None, old_lines[start:], new_lines[start:], autojunk=False)
        values["churn"] += sum((j - i) + (m - k) for op, i, j, k, m in diff.get_opcodes() if op != "equal")
        old, new = _functions(path, before), _functions(path, after)
        for name in old.keys() | new.keys():
            prev, curr = old.get(name), new.get(name)
            if prev == curr:
                continue
            values["functions_changed"] += 1
            if curr is None:
                continue
            values["token_increase"] = max(values["token_increase"], curr.tokens - (prev.tokens if prev else 0))
            if prev is None:
                values["new_functions"] += 1
                values["new_function_complexity"] = max(values["new_function_complexity"], curr.complexity)
                values["new_function_nloc"] = max(values["new_function_nloc"], curr.nloc)
                values["new_function_parameters"] = max(values["new_function_parameters"], curr.parameters)
            else:
                values["complexity_increase"] = max(values["complexity_increase"], curr.complexity - prev.complexity)
    metrics = {key: {"value": values[key], "threshold": limit, "passed": values[key] <= limit}
               for key, limit in limits.items()}
    return {"passed": all(item["passed"] for item in metrics.values()), "metrics": metrics}


def _patch_sources(patch: bytes, root: pathlib.Path) -> Dict[str, Tuple[str, str]]:
    """Materialize a unified diff in scratch space, never in the source tree.

    Git validates hunk context against copies of just the affected files. Accept
    Git's a/ and b/ prefixes or plain relative paths. Reject binary, link and
    rename patches rather than risk measuring only part of a change.
    """
    root = root.resolve(strict=True)
    if not root.is_dir() or not patch.strip():
        raise ValueError("A nonempty patch and source directory are required")
    if re.search(rb"^(?:rename |copy |(?:new file |deleted file |old |new )mode (?:120000|160000))", patch, re.M):
        raise ValueError("Renames, copies, symlinks and submodules are unsupported")
    strip = "-p1" if re.search(rb"^(?:diff --git |--- (?:a/[^\n]*|/dev/null)\n\+\+\+ (?:b/|/dev/null))", patch, re.M) else "-p0"
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        command = ["git", "apply", strip, "--whitespace=nowarn"]
        stats = subprocess.run(command + ["--numstat", "-z"], cwd=work, input=patch,
                               capture_output=True, check=True).stdout
        originals = {}
        for row in stats.rstrip(b"\0").split(b"\0"):
            added, deleted, raw = row.split(b"\t", 2)
            rel = raw.decode("utf-8")
            if not added.isdigit() or not deleted.isdigit():
                raise ValueError("Binary patches are unsupported")
            path = pathlib.Path(rel)
            if path.anchor or ".." in path.parts or ".git" in path.parts or "\\" in rel or ":" in rel:
                raise ValueError(f"Invalid patch path: {rel}")
            src = root / path
            if src.resolve() != src or (src.exists() and not src.is_file()):
                raise ValueError(f"Expected a regular source file: {rel}")
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            originals[rel] = src.read_text(encoding="utf-8") if src.exists() else ""
            if src.exists():
                target.write_bytes(originals[rel].encode("utf-8"))
        subprocess.run(command, cwd=work, input=patch, capture_output=True, check=True)
        changes = {}
        for rel, old in originals.items():
            target = work / rel
            if target.is_symlink():
                raise ValueError(f"Patch created a symlink: {rel}")
            changes[rel] = (old, target.read_text(encoding="utf-8") if target.exists() else "")
        return changes


def check_code(patch_file: os.PathLike, source_dir: os.PathLike) -> Dict[str, Any]:
    """Check a UTF-8 unified patch against its unmodified source directory.

    Return {"passed": bool, "metrics": {name: {"value": int, "threshold": int,
    "passed": bool}}}. Invalid inputs or unavailable tools fail closed with an
    error and no fabricated measurements. No Git repository is required.
    """
    try:
        patch = pathlib.Path(patch_file).read_bytes().replace(b"\r\n", b"\n")
        return _measure_changes(_patch_sources(patch, pathlib.Path(source_dir)))
    except subprocess.CalledProcessError as exc:
        return {"passed": False, "metrics": {}, "error": exc.stderr.decode("utf-8", "replace").strip()}
    except Exception as exc:
        return {"passed": False, "metrics": {}, "error": str(exc)}


# ---------------------------------------------------------------------------
# Zero-Trust Role Write-ACL, Dynamic CLI Schema & Multi-Edit AST Fence
# ---------------------------------------------------------------------------

def verify_role_write_acl_and_hygiene(
    req: PatchRequest,
    engine_dir: pathlib.Path,
    cli_schema: Optional[Dict[str, Dict[str, Any]]] = None,
    weight_resident_only: bool = False,
    startup: bool = False,
    engine_internal_only: bool = False,
    bare_direct_mode: bool = False,
    cold_only_runtime: bool = False,
) -> Tuple[bool, str, Dict[str, str]]:
    """Enforce zero-trust role write boundaries, live CLI schema choices, frozen-core lock, and multi-edit AST hygiene."""
    acl = ROLE_WRITE_ACLS.get(req.role)
    if acl is None:
        return False, f"Unknown agent role: {req.role!r} (valid roles: {sorted(ROLE_WRITE_ACLS)})", {}

    edits = req.all_edits()
    merged_launch_checks: Dict[str, Any] = {}
    for l_map in (req.launch_updates, req.prefill_launch_updates, req.decode_launch_updates):
        if l_map:
            merged_launch_checks.update(l_map)

    if engine_internal_only and not startup and (merged_launch_checks or req.env_updates):
        return (
            False,
            "Engine-Internal Optimization Mode is active (`--engine-internal-only`): external CLI `launch_overrides` "
            "and `env_overrides` MUST remain empty `{}`! Implement optimizations directly inside the inference engine "
            "source/Triton/CUDA/Ascend kernels (`search_replace_blocks` / `edits` / `cuda_extension`) so the patched "
            "engine works out-of-the-box with zero external flag changes.",
            {},
        )

    if not edits and not merged_launch_checks and not req.env_updates and not req.cuda_extension:
        return False, "Empty modification: provide `edits` (or `file_path`), `launch_updates`, `env_updates`, and/or `cuda_extension`", {}

    if req.env_updates:
        forbidden_env = {"CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "PYTHONPATH", "PATH", "LD_PRELOAD"}
        for ek in req.env_updates:
            if str(ek).strip() in forbidden_env or str(ek).startswith("OPEN_RSI_"):
                return False, f"Environment variable {ek!r} is protected and cannot be modified", {}

    is_hot_only_req = all(k in HOT_RESIDENT_KEY_NAMES for k in merged_launch_checks)

    # 1. Check launch_updates / stage_launch_updates ACL + live extracted engine CLI Schema
    if merged_launch_checks:
        forbidden_launch_env = {
            x.strip().replace("-", "_")
            for x in os.environ.get("ORSI_FORBIDDEN_LAUNCH_KEYS", "").split(",")
            if x.strip()
        }
        if bare_direct_mode:
            for lk in merged_launch_checks:
                if lk in IMMUTABLE_LAUNCH_KEYS or lk in forbidden_launch_env:
                    return False, f"Launch key {lk!r} is strictly immutable (lossless deployment contract lock)", {}
        else:
            allowed_l = set(allowed_launch_keys_for_role(req.role, cli_schema, weight_resident_only=weight_resident_only))
            for lk, lv in merged_launch_checks.items():
                if lk in IMMUTABLE_LAUNCH_KEYS or lk in forbidden_launch_env:
                    return False, f"Launch key {lk!r} is strictly immutable (lossless deployment contract lock)", {}
                if weight_resident_only and lk not in HOT_RESIDENT_KEY_NAMES:
                    return (
                        False,
                        f"Weight-Resident Fast-Iteration Mode is active (avoiding >150s weight reload)! "
                        f"Launch key {lk!r} requires a cold server restart. Use in-memory source `edits`, `cuda_extension`, "
                        f"or `hot_resident_launch_keys`: {sorted(allowed_l)}",
                        {},
                    )
                if cli_schema and lv is not None and lk not in cli_schema:
                    return (
                        False,
                        f"CLI flag `--{lk.replace('_', '-')}` does NOT exist in this engine build! "
                        f"Valid launch keys available for your role: {sorted(allowed_l)}",
                        {},
                    )
                if lk not in allowed_l:
                    return (
                        False,
                        f"Role {req.role!r} is forbidden from modifying launch key {lk!r}; your allowed keys: {sorted(allowed_l)}",
                        {},
                    )
                if lk in ("mem_fraction_static", "gpu_memory_utilization") and lv is not None:
                    if not (0.30 <= float(lv) <= 0.96):
                        return False, f"Preflight blocked: {lk}={lv} outside safe device memory envelope [0.30, 0.96]", {}

                if cli_schema and lv is not None and lk in cli_schema:
                    meta = cli_schema[lk]
                    if meta.get("is_bool") and not isinstance(lv, bool):
                        return (
                            False,
                            f"CLI flag `--{lk.replace('_', '-')}` is a boolean flag; pass `true` or `false` (got {lv!r})",
                            {},
                        )
                    choices = meta.get("choices")
                    if choices and str(lv) not in choices:
                        return (
                            False,
                            f"Invalid enum value {lv!r} for `{lk}`! Exact valid choices in this engine build: {choices}",
                            {},
                        )

    # 1B. Reject init-time-only edits (`__init__` / `load_weights`) when running weight-resident hot_code!
    if edits and is_hot_only_req and not merged_launch_checks and not startup and not bare_direct_mode and not cold_only_runtime:
        init_only = True
        for ed in edits:
            sym = (ed.symbol_name or "").strip().lower()
            is_init_sym = sym.endswith(".__init__") or sym == "__init__" or "load_weights" in sym
            is_init_src = ("def __init__" in ed.search_code or "def load_weights" in ed.search_code) and ("def forward" not in ed.search_code)
            if not (is_init_sym or is_init_src):
                init_only = False
                break
        if init_only:
            return (
                False,
                "CPU Hygiene Gate: Weight-resident `hot_code` swaps functions on an already-instantiated model; "
                "editing `__init__` or `load_weights` has ZERO runtime effect (`0.00%` speedup). "
                "Target runtime methods executed per step/batch (`forward*`, kernel dispatchers, `ScheduleBatch`, etc.)!",
                {},
            )

    # 2. Check optional C++ / Accelerator extension spec
    if req.cuda_extension is not None:
        if not acl.get("allow_cuda_ext", False):
            return False, f"Role {req.role!r} is not authorized to compile native C++/accelerator extensions", {}
        ext = req.cuda_extension
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]{2,48}$", ext.ext_name or ""):
            return False, f"Invalid `cuda_extension.ext_name` {ext.ext_name!r} (use valid C/Python identifier)", {}
        if not (ext.cuda_source or "").strip() and not (ext.cpp_source or "").strip():
            return False, "`cuda_extension` must contain non-empty `cuda_source` or `cpp_source` code", {}
        combined_src = (ext.cuda_source or "") + "\n" + (ext.cpp_source or "")
        if "PYBIND11_MODULE" not in combined_src:
            return (
                False,
                f"`cuda_extension` must define `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` so `{ext.ext_name}` can be imported in Python",
                {},
            )

    if not edits and req.cuda_extension is None:
        return True, "ok", {}

    # 3. Apply arbitrary-count multi-location / multi-file edits atomically in memory
    orig_sources: Dict[str, str] = {}
    working_sources: Dict[str, str] = {}
    declared_symbols_by_file: Dict[str, List[str]] = {}

    for idx, ed in enumerate(edits):
        rel = (ed.file_path or "").strip().lstrip("/")
        if not (engine_dir / rel).is_file() and (engine_dir / "python" / rel).is_file():
            rel = "python/" + rel
            ed.file_path = rel
        if not rel or ".." in pathlib.Path(rel).parts:
            return False, f"Edit #{idx+1}: illegal or empty file_path {rel!r}", {}
        for fpat in FROZEN_CORE_PATTERNS:
            if fnmatch.fnmatch(rel, fpat) or fnmatch.fnmatch(pathlib.Path(rel).name, fpat):
                return False, f"Edit #{idx+1}: security violation — {rel} matches frozen core pattern {fpat}", {}
        if not any(_glob_matches(rel, g) for g in acl["allowed_file_globs"]):
            return (
                False,
                f"Edit #{idx+1}: role {req.role!r} write-fence blocked {rel!r} (allowed globs: {acl['allowed_file_globs']})",
                {},
            )

        target_fp = (engine_dir / rel).resolve()
        if not target_fp.is_file():
            return False, f"Edit #{idx+1}: target file does not exist in engine: {rel}", {}
        if not ed.search_code or not ed.replace_code:
            return False, f"Edit #{idx+1} ({rel}): requires non-empty `search_code` and `replace_code`", {}
        if ed.search_code == ed.replace_code:
            return False, f"Edit #{idx+1} ({rel}): no-op edit (`search_code` == `replace_code`)", {}

        for bad_tok in ("breakpoint()", "pdb.set_trace", "# PROBE", "os._exit("):
            if bad_tok in ed.replace_code and bad_tok not in ed.search_code:
                return False, f"Edit #{idx+1} ({rel}): hygiene gate blocked forbidden statement `{bad_tok}`", {}

        if rel not in working_sources:
            raw_orig = target_fp.read_text(encoding="utf-8")
            orig_sources[rel] = raw_orig
            working_sources[rel] = raw_orig

        cur_src = working_sources[rel]
        occ = cur_src.count(ed.search_code)
        if occ == 0:
            first_ln = ed.search_code.strip().splitlines()[0].strip() if ed.search_code.strip() else ""
            near = [
                f"L{ln_no}: {ln_txt}"
                for ln_no, ln_txt in enumerate(cur_src.splitlines(), 1)
                if first_ln and first_ln[:28] in ln_txt
            ][:3]
            hint = f" Closest lines in {rel}: {near}" if near else ""
            return (
                False,
                f"Edit #{idx+1} ({rel}): `search_code` not found verbatim (check exact indentation/whitespace).{hint}",
                {},
            )
        if occ > 1:
            return (
                False,
                f"Edit #{idx+1} ({rel}): `search_code` matched {occ} locations; include 2-3 surrounding lines to disambiguate",
                {},
            )

        working_sources[rel] = cur_src.replace(ed.search_code, ed.replace_code, 1)
        if ed.symbol_name:
            declared_symbols_by_file.setdefault(rel, []).append(ed.symbol_name.split(".", 1)[0].strip())

    # 4. Full AST syntax check + Symbol-level fence on every modified Python file
    for rel, final_src in working_sources.items():
        if not rel.endswith(".py"):
            continue
        orig_src = orig_sources[rel]
        try:
            old_tree = ast.parse(orig_src, filename=rel)
            new_tree = ast.parse(final_src, filename=rel)
        except SyntaxError as syn_exc:
            src_lines = final_src.splitlines()
            err_ln = syn_exc.lineno or 1
            lo = max(0, err_ln - 3)
            hi = min(len(src_lines), err_ln + 2)
            ctx_block = " | ".join(f"L{i+1}:{src_lines[i]}" for i in range(lo, hi))
            return (
                False,
                f"Python SyntaxError in {rel} at line {err_ln}: {syn_exc.msg}. Context: [{ctx_block}]",
                {},
            )

        allowed_roots = set(declared_symbols_by_file.get(rel) or [])
        old_defs = {
            n.name: ast.dump(n)
            for n in old_tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        new_defs = {
            n.name: ast.dump(n)
            for n in new_tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        valid_roots = allowed_roots & set(old_defs)
        if valid_roots:
            changed_top = [
                k for k in (set(old_defs) & set(new_defs))
                if old_defs[k] != new_defs[k] and k not in valid_roots and not k.startswith("_orsi_")
            ]
            unrelated_cls = [
                k for k in changed_top
                if any(isinstance(n, ast.ClassDef) and n.name == k for n in old_tree.body)
            ]
            if unrelated_cls:
                return (
                    False,
                    f"AST symbol fence blocked in {rel}: declared symbols {sorted(valid_roots)} accidentally mutated unrelated class {unrelated_cls}",
                    {},
                )

    # Evaluation gate: inspect the exact sources assembled by the ACL verifier
    # before native compilation, dispatch or any experiment. The scheduler
    # repeats this preflight at rebase, so a queued patch cannot reuse a stale
    # pass. Keep synthetic extension inputs out of the engine write set.
    changes = {path: (orig_sources[path], src) for path, src in working_sources.items()}
    if req.cuda_extension is not None:
        ext = req.cuda_extension
        for suffix, source in (("cpp", ext.cpp_source), ("cu", ext.cuda_source)):
            if source:
                changes[f"<extension>/{ext.ext_name}.{suffix}"] = ("", source)
    try:
        report = _measure_changes(changes)
    except Exception as exc:
        return False, f"Code check failed: {exc}", {}
    if not report["passed"]:
        failures = [f"{name}={metric['value']} > {metric['threshold']}"
                    for name, metric in report["metrics"].items() if not metric["passed"]]
        return False, "Code check rejected: " + ", ".join(failures), {}
    return True, "ok", working_sources

