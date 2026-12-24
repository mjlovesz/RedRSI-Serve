"""All-Rank Weight-Resident Hot-Swap Hook for SGLang Workers (`sglang_hot_hook.py`).

Loaded automatically via `sitecustomize.py` when `OPEN_RSI_V12_HOT_HOOK=1`.
Extends SGLang's native all-rank ZMQ control RPC (`POST /set_internal_state`) with `__orsi_cmd__`
so all TP ranks (e.g. TP0..TP3 holding 410GB+ model weights in HBM) execute hot code/method swaps,
live scheduler parameter updates, CUDA Graph recaptures, and synchronous graph restoration.
"""

from __future__ import annotations

import enum
import ast
import functools
import importlib
import importlib.machinery
import inspect
import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

_ACTIVE_BACKUP: Optional[Dict[str, Any]] = None
_GRAPH_DIRTY: bool = False
_CALL_COUNTS: Dict[str, int] = {}
_EAGER_CALL_COUNTS: Dict[str, int] = {}
_HOOK_INSTALLED = False
_LAST_GRAPH_STAGES = []


def _record_installation(patched: bool, error: str = "") -> None:
    root = os.environ.get("OPEN_RSI_V12_CMD_DIR")
    if not root:
        return
    try:
        path = pathlib.Path(root) / f"hook_install_{os.getpid()}.json"
        starttime=pathlib.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
        path.write_text(json.dumps({"pid": os.getpid(), "patched": patched, "error": error,
                                    "starttime":starttime,
                                    "target": _LazyInternalStatePostImportFinder.TARGET, "ts": time.time()}))
    except OSError:
        pass


def _resolved_runtime_launch():
    try:
        from sglang.srt.runtime_context import get_context
        raw = get_context().resolved_server_args_dict()
        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items() if not any(s in str(k).lower() for s in ('api_key', 'password', 'secret', 'watermark'))}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            return value if isinstance(value, (str, int, float, bool, type(None))) else str(type(value).__name__)
        return clean(raw)
    except Exception:
        return {}


def _const_semantics_key(val: Any) -> Any:
    if hasattr(val, "co_code"):
        return _code_semantics_key(val)
    if isinstance(val, tuple):
        return tuple(_const_semantics_key(x) for x in val)
    return val


def _code_semantics_key(code_obj: Any) -> Any:
    """Line-number-invariant bytecode signature (ignores shifted `co_firstlineno`/`co_linetable`)."""
    return (
        code_obj.co_code,
        code_obj.co_names,
        code_obj.co_varnames,
        code_obj.co_freevars,
        code_obj.co_cellvars,
        code_obj.co_argcount,
        getattr(code_obj, "co_posonlyargcount", 0),
        code_obj.co_kwonlyargcount,
        code_obj.co_flags,
        tuple(_const_semantics_key(c) for c in code_obj.co_consts),
    )


def _callables_semantically_identical(fn_a: Any, fn_b: Any) -> bool:
    """Compare functions across `@torch.no_grad()` / `@functools.wraps` decorators & line shifts."""
    # Class dictionaries store descriptors, not bound methods. Binding is
    # itself semantic, even when the underlying function is unchanged.
    if type(fn_a) in (classmethod, staticmethod) or type(fn_b) in (classmethod, staticmethod):
        if type(fn_a) is not type(fn_b):
            return False
        fn_a, fn_b = fn_a.__func__, fn_b.__func__
    try:
        ua = inspect.unwrap(fn_a)
        ub = inspect.unwrap(fn_b)
    except Exception:
        ua, ub = fn_a, fn_b
    if not (inspect.isfunction(ua) and inspect.isfunction(ub)):
        return False
    return (
        _code_semantics_key(ua.__code__) == _code_semantics_key(ub.__code__)
        and ua.__defaults__ == ub.__defaults__
        and ua.__kwdefaults__ == ub.__kwdefaults__
    )


def _wrap_callable_with_counter(fn: Any, sym_key: str) -> Any:
    """Wrap a pure Python function with a lightweight C-speed execution counter (tracks graph-capture + eager calls)."""
    if type(fn) in (classmethod, staticmethod):
        counted = _wrap_callable_with_counter(fn.__func__, sym_key)
        return fn if counted is fn.__func__ else type(fn)(counted)
    if not inspect.isfunction(fn) or getattr(fn, "_orsi_counted", False):
        return fn
    _CALL_COUNTS[sym_key] = 0
    _EAGER_CALL_COUNTS[sym_key] = 0

    @functools.wraps(fn)
    def _counted(*args: Any, **kwargs: Any) -> Any:
        _CALL_COUNTS[sym_key] = _CALL_COUNTS.get(sym_key, 0) + 1
        _EAGER_CALL_COUNTS[sym_key] = _EAGER_CALL_COUNTS.get(sym_key, 0) + 1
        return fn(*args, **kwargs)

    _counted._orsi_counted = True  # type: ignore[attr-defined]
    return _counted


def _collect_runtime_stats(scheduler: Any) -> Dict[str, Any]:
    mem_alloc_gb = 0.0
    mem_res_gb = 0.0
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                mem_alloc_gb = round(float(torch_mod.cuda.memory_allocated()) / (1024 ** 3), 2)
                mem_res_gb = round(float(torch_mod.cuda.memory_reserved()) / (1024 ** 3), 2)
            elif hasattr(torch_mod, "npu") and torch_mod.npu.is_available():
                mem_alloc_gb = round(float(torch_mod.npu.memory_allocated()) / (1024 ** 3), 2)
    except Exception:
        pass
    sa = getattr(scheduler, "server_args", None)
    disagg_mode = str(getattr(sa, "disaggregation_mode", "null") or "null")
    return {
        "ok": True,
        "disaggregation_mode": disagg_mode,
        "call_counts": dict(_CALL_COUNTS),
        "eager_call_counts": dict(_EAGER_CALL_COUNTS),
        "mem_allocated_gb": mem_alloc_gb,
        "mem_reserved_gb": mem_res_gb,
        "resident_buffer_rows": _resident_buffer_rows(),
    }


def _execution_capabilities(scheduler):
    runner = getattr(getattr(scheduler, 'tp_worker', None), 'model_runner', None)
    backend = getattr(runner, 'attn_backend', None)
    flags = {}
    for name in dir(backend):
        if not name.startswith('supports_'):
            continue
        try:
            value = getattr(backend, name)
            if isinstance(value, bool):
                flags[name] = value
        except Exception:
            continue
    devices=[]
    torch=sys.modules.get('torch')
    try:
        # Query the already initialized execution runtime, without creating a
        # separate CUDA context. NVML can advertise a different compatibility ID.
        if torch is not None and torch.cuda.is_initialized():
            for index in range(torch.cuda.device_count()):
                prop=torch.cuda.get_device_properties(index)
                devices.append({'index':index,'name':prop.name,'capability':[prop.major,prop.minor],
                                'memory_bytes':prop.total_memory})
    except Exception:
        pass
    resolved={}
    for name,value in getattr(backend,'__dict__',{}).items():
        if not any(key in name.lower() for key in ('backend','impl','kernel','graph','head','rank','union','dtype','scale')):
            continue
        if isinstance(value,(str,int,float,bool)) or value is None:
            if isinstance(value,str) and any(key in name.lower() for key in ('secret','password','api_key')):
                continue
            resolved[name]=value
    pool = getattr(runner, 'req_to_token_pool', None) or getattr(scheduler, 'req_to_token_pool', None)
    pool_size = int(getattr(pool, 'size', 0) or 0)
    pool_cls = type(pool).__name__ if pool is not None else ''
    if pool is not None and hasattr(pool, 'orsi_can_expand_in_place'):
        pool_expandable = bool(pool.orsi_can_expand_in_place())
    elif pool is not None and hasattr(pool, 'orsi_expand_in_place'):
        pool_expandable = True
    else:
        # Un-retrofitted ReqToTokenPool reallocates storage data_ptr on `.resize_()`, invalidating
        # cached pointers / pre-sized metadata slabs in DeepseekV4 / DSA / FA3 attention backends.
        pool_expandable = False
    decode_capture_bs = list(
        getattr(runner, 'decode_cuda_graph_capture_bs', None)
        or getattr(getattr(runner, 'decode_cuda_graph_runner', None), 'capture_bs', None)
        or []
    )
    prefill_graph_backend = 'disabled'
    decode_graph_backend = 'disabled'
    try:
        from sglang.srt.runtime_context import get_exec
        cg_cfg = get_exec().graph.cuda_graph_config
        prefill_graph_backend = str(getattr(cg_cfg.prefill, 'backend', 'disabled'))
        decode_graph_backend = str(getattr(cg_cfg.decode, 'backend', 'disabled'))
    except Exception:
        pass
    return {'attention_backend_class':type(backend).__module__+'.'+type(backend).__qualname__ if backend is not None else None,
            'attention_capabilities':flags,
            'resolved_attention_settings':resolved,
            'cuda_runtime_devices':devices,
            'req_pool_size':pool_size,
            'req_pool_class':pool_cls,
            'req_pool_expandable':pool_expandable,
            'decode_graph_capture_bs':decode_capture_bs,
            'prefill_graph_backend':prefill_graph_backend,
            'decode_graph_backend':decode_graph_backend,
            'spec_active':bool(getattr(scheduler,'draft_worker',None) is not None),
            'scope':'capabilities of the instantiated accepted backend; a different backend requires revalidation'}


def _resident_buffer_rows():
    capacities = {}
    for name, module in list(sys.modules.items()):
        if module is None or 'communicat' not in name:
            continue
        buffers = getattr(module, '_BUFS', None)
        if isinstance(buffers, list):
            rows = [int(getattr(b, 'max_rows', 0) or 0) for b in buffers if getattr(b, 'max_rows', 0)]
            if rows:
                capacities[name] = min(rows)
    return capacities


def _disable_call_counters() -> None:
    """Keep diagnostic counts, remove Python wrappers before performance timing."""
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(("sglang", "vllm", "rtp_llm", "mindie")):
            continue
        for key, obj in list(vars(mod).items()):
            if inspect.isfunction(obj) and getattr(obj, "_orsi_counted", False):
                setattr(mod, key, obj.__wrapped__)
            elif inspect.isclass(obj) and getattr(obj, "__module__", "") == name:
                for attr, fn in list(vars(obj).items()):
                    descriptor = type(fn) if type(fn) in (classmethod, staticmethod) else None
                    func = fn.__func__ if descriptor else fn
                    if inspect.isfunction(func) and getattr(func, "_orsi_counted", False):
                        original = func.__wrapped__
                        setattr(obj, attr, descriptor(original) if descriptor else original)


def _call_recapture_all(mr: Any, scheduler: Any) -> bool:
    if getattr(scheduler, "draft_worker", None) is not None:
        return _recapture_code_graphs_cleanly(mr, scheduler=scheduler)
    return _recapture_code_graphs_cleanly(mr)


def _call_recapture_decode(mr: Any, scheduler: Any) -> bool:
    if getattr(scheduler, "draft_worker", None) is not None:
        return _recapture_decode_graph_cleanly(mr, scheduler=scheduler)
    return _recapture_decode_graph_cleanly(mr)


def _maybe_recapture_draft_worker_graphs(scheduler: Optional[Any]) -> None:
    """When speculative decoding (NEXTN / EAGLE / MTP) is active, recapture draft_worker CUDA graphs in sync."""
    global _LAST_GRAPH_STAGES
    if scheduler is None:
        return
    dw = getattr(scheduler, "draft_worker", None)
    if dw is None:
        return
    if hasattr(dw, "_capture_cuda_graphs"):
        dw._capture_cuda_graphs()
        if "spec_draft" not in _LAST_GRAPH_STAGES:
            _LAST_GRAPH_STAGES.append("spec_draft")


def _recapture_decode_graph_cleanly(mr: Any, scheduler: Optional[Any] = None) -> bool:
    """Release existing CUDA graph pool cycle via SGLang's elastic helper, then recapture decode graphs in-place."""
    global _LAST_GRAPH_STAGES
    _LAST_GRAPH_STAGES = []
    if mr is None:
        return False
    decode = getattr(mr, 'decode_cuda_graph_runner', None)
    eager = getattr(mr, 'eager_runner', None)
    _sa = getattr(mr, "server_args", None)
    if str(getattr(_sa, "attention_backend", "") or "") == "kunlun":
        if decode is not None and decode is not eager:
            # Preserve boot-captured Kunlun XPU decode graph in-place so repeated
            # torch_xmlir / BKCL graph destroy+recapture never corrupts XPU graph memory.
            _LAST_GRAPH_STAGES = ["kunlun_decode_graph_preserved"]
            return False
    want_disabled = False
    try:
        from sglang.srt.runtime_context import get_exec
        from sglang.srt.model_executor.cuda_graph_config import Backend
        want_disabled = (get_exec().graph.cuda_graph_config.decode.backend == Backend.DISABLED)
    except Exception:
        pass
    try:
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            drop_elastic_cuda_graph_state,
        )
        if decode is not None and decode is not eager:
            drop_elastic_cuda_graph_state(
                decode_runner=decode,
                eager_runner=eager,
            )
        mr.decode_cuda_graph_runner = None
        if want_disabled:
            mr.decode_cuda_graph_captured = False
            mr.decode_cuda_graph_capture_bs = []
            _LAST_GRAPH_STAGES = ['decode_disabled']
            _maybe_recapture_draft_worker_graphs(scheduler)
            return True
        if hasattr(mr, "graph_shared_output"):
            try:
                from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
                refreshed_gso = GraphSharedOutput.create_for_model_runner(mr)
                if refreshed_gso is not None:
                    mr.graph_shared_output = refreshed_gso
            except Exception:
                pass
        mr.init_decode_cuda_graph()
        _LAST_GRAPH_STAGES = ['decode']
        _maybe_recapture_draft_worker_graphs(scheduler)
        return True
    except Exception as exc:
        raise RuntimeError(f"Decode graph recapture failed; worker recovery required: {exc}") from exc


def _recapture_code_graphs_cleanly(mr: Any, scheduler: Optional[Any] = None) -> bool:
    """Recapture affected prefill and decode paths while retaining eager buffers.

    Rebuilding ModelRunner/EagerRunner would allocate new shared/symmetric
    buffers. The native phase capture API reuses the existing buffer envelope.
    """
    global _LAST_GRAPH_STAGES
    _LAST_GRAPH_STAGES = []
    if mr is None:
        return False
    prefill = getattr(mr, 'prefill_cuda_graph_runner', None)
    eager = getattr(mr, 'eager_runner', None)
    want_prefill = False
    try:
        from sglang.srt.runtime_context import get_exec
        from sglang.srt.model_executor.cuda_graph_config import Backend
        want_prefill = (get_exec().graph.cuda_graph_config.prefill.backend != Backend.DISABLED)
    except Exception:
        want_prefill = (prefill is not None and prefill is not eager)
    if (prefill is None or prefill is eager) and not want_prefill:
        return _recapture_decode_graph_cleanly(mr, scheduler=scheduler)
    try:
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            drop_elastic_cuda_graph_state, capture_prefill_graph)
        decode = getattr(mr, 'decode_cuda_graph_runner', None)
        had_decode = decode is not None and decode is not eager
        if prefill is not None and prefill is not eager:
            drop_elastic_cuda_graph_state(decode_runner=prefill, eager_runner=eager)
        if had_decode:
            drop_elastic_cuda_graph_state(decode_runner=decode, eager_runner=eager)
        mr.prefill_cuda_graph_runner = eager
        if had_decode:
            mr.decode_cuda_graph_runner = None
        if want_prefill:
            capture = capture_prefill_graph(model_runner=mr, eager_runner=eager)
            mr.prefill_cuda_graph_runner = capture.runner
            _LAST_GRAPH_STAGES = ['prefill']
        else:
            _LAST_GRAPH_STAGES = ['prefill_disabled']
        _recapture_decode_graph_cleanly(mr, scheduler=scheduler)
        if 'prefill' not in _LAST_GRAPH_STAGES and want_prefill:
            _LAST_GRAPH_STAGES.insert(0, 'prefill')
        return True
    except Exception as exc:
        raise RuntimeError(f'Prefill/decode graph recapture failed; worker recovery required: {exc}') from exc


def _write_rank0_status(cmd: Dict[str, Any], payload: Dict[str, Any]) -> None:
    status_file = cmd.get("status_file")
    if not status_file:
        return
    try:
        from sglang.srt.runtime_context import get_parallel
        if get_parallel().tp_rank != 0:
            return
    except Exception:
        pass
    try:
        with open(str(status_file), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except OSError:
        pass


class _ColdImportRequiredError(RuntimeError):
    """Raised before mutating worker state when a patch requires cold module import."""


def _is_benign_header_stmt(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
        return True
    if isinstance(node, ast.Try):
        sub = list(node.body) + [s for h in node.handlers for s in h.body] + list(node.orelse) + list(node.finalbody)
        return all(isinstance(s, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass)) for s in sub)
    if isinstance(node, ast.If):
        sub = list(node.body) + list(node.orelse)
        return all(isinstance(s, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass)) for s in sub)
    return False


def _changed_module_code(original_source: str, new_source: str, filename: str):
    """Compile changed definitions without replaying module registration/initialization.

    Unchanged AST statements already ran in the resident process. Benign import/docstring
    changes execute in-place; deletions of active definitions require a cold import.
    """
    before = ast.parse(original_source)
    after = ast.parse(new_source)

    def identity(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return ("definition", node.name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return ("assignment", tuple(ast.dump(t, include_attributes=False) for t in targets))
        return ("statement", ast.dump(node, include_attributes=False))

    old = {identity(n): (n, ast.dump(n, include_attributes=False)) for n in before.body}
    new_ids = {identity(n) for n in after.body}
    for k, (orig_node, _) in old.items():
        if k not in new_ids and not _is_benign_header_stmt(orig_node):
            raise _ColdImportRequiredError("Hot module deletion/replacement needs a cold import transaction")

    changed = []
    for node in after.body:
        prev_entry = old.get(identity(node))
        if prev_entry is not None and prev_entry[1] == ast.dump(node, include_attributes=False):
            continue
        if not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign))
            or _is_benign_header_stmt(node)
        ):
            raise _ColdImportRequiredError("Changed top-level executable statements require a cold import transaction")
        changed.append(node)
    module = ast.Module(body=changed, type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, filename, "exec")


def _apply_hot_code(scheduler: Any, cmd: Dict[str, Any]) -> Dict[str, Any]:
    global _ACTIVE_BACKUP
    t0 = time.monotonic()
    recapture = bool(cmd.get("recapture_decode_graph", False))
    modules_payload: List[Dict[str, str]] = list(cmd.get("modules") or [])
    if not modules_payload and cmd.get("module_name"):
        modules_payload.append({"module_name": str(cmd["module_name"]), "new_source": str(cmd["new_source"])})
        if "original_source" in cmd:
            modules_payload[-1]["original_source"] = cmd["original_source"]

    # Force dynamic import cache refresh so newly CPU-compiled C++/CUDA `.so` extensions are visible immediately
    importlib.invalidate_caches()

    restorers: List[Callable[[], None]] = []
    rebound_symbols: List[str] = []

    try:
        for m_entry in modules_payload:
            mod_name = str(m_entry["module_name"])
            new_source = str(m_entry["new_source"])
            mod = sys.modules.get(mod_name)
            if mod is None:
                mod = importlib.import_module(mod_name)

            file_path = getattr(mod, "__file__", mod_name) or mod_name
            old_mod_dict = dict(mod.__dict__)

            exec_ns = dict(mod.__dict__)
            original_source = m_entry.get("original_source")
            code_obj = (_changed_module_code(original_source, new_source, file_path)
                        if original_source is not None else compile(new_source, file_path, "exec"))
            exec(code_obj, exec_ns)

            for name, new_val in exec_ns.items():
                if name.startswith("__") and name.endswith("__"):
                    continue
                old_val = old_mod_dict.get(name, inspect.Parameter.empty)
                if old_val is new_val:
                    continue

                if inspect.isclass(old_val) and inspect.isclass(new_val):
                    if issubclass(old_val, enum.Enum):
                        continue
                    for attr_k, attr_v in new_val.__dict__.items():
                        if attr_k in ("__dict__", "__weakref__", "__doc__", "__module__", "__annotations__", "__slots__"):
                            continue
                        had_attr = attr_k in old_val.__dict__
                        prev_attr = old_val.__dict__.get(attr_k)
                        if prev_attr is attr_v:
                            continue
                        if _callables_semantically_identical(prev_attr, attr_v):
                            continue
                        sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}.{attr_k}"
                        wrapped_attr = _wrap_callable_with_counter(attr_v, sym_tag)
                        try:
                            setattr(old_val, attr_k, wrapped_attr)
                        except (AttributeError, TypeError):
                            continue
                        rebound_symbols.append(sym_tag)

                        def _restore_cls_attr(c=old_val, k=attr_k, had=had_attr, pv=prev_attr) -> None:
                            if had:
                                setattr(c, k, pv)
                            else:
                                try:
                                    delattr(c, k)
                                except AttributeError:
                                    pass

                        restorers.append(_restore_cls_attr)
                    continue

                if _callables_semantically_identical(old_val, new_val):
                    continue
                sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}"
                bound_val = _wrap_callable_with_counter(new_val, sym_tag)
                mod.__dict__[name] = bound_val
                rebound_symbols.append(sym_tag)

                # Clear Triton JIT caches on sibling JITFunctions so modified device sub-kernels re-compile!
                if hasattr(new_val, "cache") and hasattr(new_val, "run"):
                    for sib_v in list(mod.__dict__.values()):
                        for cache_attr in ("cache", "device_caches"):
                            c_obj = getattr(sib_v, cache_attr, None)
                            if isinstance(c_obj, dict):
                                c_obj.clear()

                def _restore_mod_attr(m=mod, k=name, ov=old_val) -> None:
                    if ov is inspect.Parameter.empty:
                        m.__dict__.pop(k, None)
                    else:
                        m.__dict__[k] = ov
                    if hasattr(ov, "cache") and hasattr(ov, "run"):
                        for sib_v in list(m.__dict__.values()):
                            for cache_attr in ("cache", "device_caches"):
                                c_obj = getattr(sib_v, cache_attr, None)
                                if isinstance(c_obj, dict):
                                    c_obj.clear()

                restorers.append(_restore_mod_attr)

                if old_val is not inspect.Parameter.empty and (callable(old_val) or hasattr(old_val, "run")):
                    for sm_name, sm_obj in list(sys.modules.items()):
                        if sm_obj is None or sm_obj is mod or not sm_name.startswith(("sglang", "vllm", "rtp_llm", "mindie")):
                            continue
                        sm_dict = getattr(sm_obj, "__dict__", None)
                        if isinstance(sm_dict, dict) and sm_dict.get(name) is old_val:
                            sm_dict[name] = bound_val

                            def _restore_alias(target_d=sm_dict, k=name, ov=old_val) -> None:
                                target_d[k] = ov

                            restorers.append(_restore_alias)
    except Exception:
        for fn in reversed(restorers):
            try:
                fn()
            except Exception:
                pass
        raise

    previous_graph_change = bool((_ACTIVE_BACKUP or {}).get("graph_recaptured"))
    combined_restorers = list((_ACTIVE_BACKUP or {}).get("restorers") or []) + restorers
    _ACTIVE_BACKUP = {"type": "hot_code", "restorers": combined_restorers,
                      "graph_recaptured": previous_graph_change}
    global _GRAPH_DIRTY
    graph_recaptured = False
    if recapture or _GRAPH_DIRTY:
        mr = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
        _ACTIVE_BACKUP['graph_recaptured'] = True
        graph_recaptured = _call_recapture_all(mr, scheduler)
        if graph_recaptured:
            _GRAPH_DIRTY = False

    _ACTIVE_BACKUP = {
        "type": "hot_code",
        "restorers": combined_restorers,
        "graph_recaptured": graph_recaptured or bool((_ACTIVE_BACKUP or {}).get("graph_recaptured")),
    }
    return {
        "ok": True,
        "rebound_symbols": rebound_symbols[:30],
        "graph_recaptured": graph_recaptured,
        "graph_stages_recaptured": list(_LAST_GRAPH_STAGES) if graph_recaptured else [],
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _expand_req_pool_if_needed(
    scheduler: Any,
    mr: Any,
    target_max_reqs: int,
    restorers: Optional[List[Callable[[], None]]] = None,
) -> Dict[str, Any]:
    """Expand plain ReqToTokenPool in-place (<5ms) via `.resize_()` preserving Tensor identity."""
    pool = getattr(mr, "req_to_token_pool", None) or getattr(scheduler, "req_to_token_pool", None)
    if pool is None or int(target_max_reqs) <= int(getattr(pool, "size", 0) or 0):
        return {"expanded": False}
    old_size = int(pool.size)
    old_alloc = int(pool._alloc_size)
    if hasattr(pool, "orsi_expand_in_place"):
        res = dict(pool.orsi_expand_in_place(int(target_max_reqs)))
    else:
        raise RuntimeError(
            f"{type(pool).__name__} (boot size={pool.size}) lacks native `orsi_expand_in_place` attention-pointer rebind; "
            f"raising max_running_requests to {target_max_reqs} requires structural cold_restart (worker recovery required)."
        )
    if res.get("expanded") and restorers is not None:
        def _restore_pool(p=pool, osz=old_size, oal=old_alloc) -> None:
            p.req_to_token.resize_((oal, p.max_context_len))
            p.req_generation.resize_((oal,))
            p.size = osz
            p._alloc_size = oal
            p.free_slots = list(range(1, oal))

        restorers.append(_restore_pool)
    return res


def _mutate_live_cuda_graph_config_in_place(
    updates: Dict[str, Any],
    restorers: List[Callable[[], None]],
) -> bool:
    """Publish an updated `CudaGraphConfig` via `with_phase` + `RuntimeContext.override` (respecting frozen PhaseConfig)."""
    graph_keys = {
        "cuda_graph_max_bs", "cuda_graph_max_bs_decode", "cuda_graph_bs", "cuda_graph_bs_decode",
        "disable_cuda_graph", "disable_decode_cuda_graph", "cuda_graph_backend_decode",
        "disable_prefill_cuda_graph", "cuda_graph_backend_prefill",
        "cuda_graph_max_bs_prefill", "cuda_graph_bs_prefill", "cuda_graph_max_seq_len_prefill",
        "max_running_requests",
    }
    if not (set(updates) & graph_keys):
        return False
    from sglang.srt.runtime_context import get_context, get_exec
    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

    ctx = get_context()
    old_cg = get_exec().graph.cuda_graph_config
    new_cg = old_cg
    dec_changes: Dict[str, Any] = {}
    pref_changes: Dict[str, Any] = {}

    if "disable_cuda_graph" in updates:
        if updates["disable_cuda_graph"]:
            dec_changes["backend"] = Backend.DISABLED
            pref_changes["backend"] = Backend.DISABLED
        elif old_cg.decode.backend == Backend.DISABLED:
            dec_changes["backend"] = Backend.FULL
    if "disable_decode_cuda_graph" in updates:
        dec_changes["backend"] = Backend.DISABLED if updates["disable_decode_cuda_graph"] else Backend.FULL
    if "cuda_graph_backend_decode" in updates and updates["cuda_graph_backend_decode"] is not None:
        dec_changes["backend"] = str(updates["cuda_graph_backend_decode"])
    if "disable_prefill_cuda_graph" in updates:
        pref_changes["backend"] = Backend.DISABLED if updates["disable_prefill_cuda_graph"] else Backend.BREAKABLE
    if "cuda_graph_backend_prefill" in updates and updates["cuda_graph_backend_prefill"] is not None:
        pref_changes["backend"] = str(updates["cuda_graph_backend_prefill"])

    dec_max = updates.get("cuda_graph_max_bs_decode", updates.get("cuda_graph_max_bs"))
    if dec_max is None and "max_running_requests" in updates and updates["max_running_requests"] is not None:
        cur_max = int(getattr(old_cg.decode, "max_bs", 0) or (max(old_cg.decode.bs) if old_cg.decode.bs else 0))
        if int(updates["max_running_requests"]) > cur_max:
            dec_max = int(updates["max_running_requests"])
    if dec_max is not None:
        dec_max_i = int(dec_max)
        dec_changes["max_bs"] = dec_max_i
        if "cuda_graph_bs_decode" not in updates and "cuda_graph_bs" not in updates:
            bs_list = [1, 2, 4, 8] + list(range(16, min(dec_max_i, 256) + 1, 8)) + list(range(272, dec_max_i + 1, 16))
            bs_list = sorted({b for b in bs_list if 1 <= b <= dec_max_i} | ({dec_max_i} if dec_max_i >= 1 else set()))
            dec_changes["bs"] = bs_list

    dec_bs = updates.get("cuda_graph_bs_decode", updates.get("cuda_graph_bs"))
    if dec_bs is not None and isinstance(dec_bs, (list, tuple)):
        bs_clean = [int(x) for x in dec_bs]
        dec_changes["bs"] = bs_clean
        if bs_clean:
            dec_changes["max_bs"] = max(bs_clean)

    if "cuda_graph_max_bs_prefill" in updates and updates["cuda_graph_max_bs_prefill"] is not None:
        pref_changes["max_bs"] = int(updates["cuda_graph_max_bs_prefill"])
    if "cuda_graph_bs_prefill" in updates and isinstance(updates["cuda_graph_bs_prefill"], (list, tuple)):
        pref_changes["bs"] = [int(x) for x in updates["cuda_graph_bs_prefill"]]
    if "cuda_graph_max_seq_len_prefill" in updates and updates["cuda_graph_max_seq_len_prefill"] is not None:
        pref_changes["max_seq_len"] = int(updates["cuda_graph_max_seq_len_prefill"])

    if not dec_changes and not pref_changes:
        return False
    if dec_changes:
        new_cg = with_phase(new_cg, Phase.DECODE, **dec_changes)
    if pref_changes:
        new_cg = with_phase(new_cg, Phase.PREFILL, **pref_changes)

    ctx.override(source="update_server_args", cuda_graph_config=new_cg)

    def _restore_cg(c=ctx, prev_cg=old_cg) -> None:
        c.override(source="update_server_args", cuda_graph_config=prev_cg)

    restorers.append(_restore_cg)
    return True


def _apply_hot_sched(scheduler: Any, cmd: Dict[str, Any]) -> Dict[str, Any]:
    global _ACTIVE_BACKUP
    t0 = time.monotonic()
    sa = getattr(scheduler, "server_args", None)
    mr = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    disagg_mode = str(getattr(sa, "disaggregation_mode", "null") or "null")

    updates: Dict[str, Any] = dict(cmd.get("updates") or {})
    if disagg_mode == "prefill" and cmd.get("prefill_updates"):
        updates.update(dict(cmd["prefill_updates"]))
    elif disagg_mode == "decode" and cmd.get("decode_updates"):
        updates.update(dict(cmd["decode_updates"]))
    elif disagg_mode not in ("prefill", "decode"):
        if cmd.get("prefill_updates"):
            updates.update(dict(cmd["prefill_updates"]))
        if cmd.get("decode_updates"):
            updates.update(dict(cmd["decode_updates"]))

    # Normalize legacy CLI aliases to SGLang RuntimeContext field names
    if "cuda_graph_max_bs" in updates and "cuda_graph_max_bs_decode" not in updates:
        updates["cuda_graph_max_bs_decode"] = updates["cuda_graph_max_bs"]
    if "cuda_graph_bs" in updates and "cuda_graph_bs_decode" not in updates:
        updates["cuda_graph_bs_decode"] = updates["cuda_graph_bs"]

    symm_max_rows = 0
    for sm_name, sm_mod in list(sys.modules.items()):
        if sm_mod is None or "communicat" not in sm_name:
            continue
        bufs = getattr(sm_mod, "_BUFS", None)
        if isinstance(bufs, list) and bufs:
            caps = [int(getattr(b, "max_rows", 0) or 0) for b in bufs if getattr(b, "max_rows", 0)]
            if caps:
                symm_max_rows = min(caps) if symm_max_rows == 0 else min(symm_max_rows, min(caps))

    if "chunked_prefill_size" in updates:
        cp_val = updates["chunked_prefill_size"]
        if cp_val is None or int(cp_val) <= 0:
            raise ValueError("`chunked_prefill_size` must be a positive integer in weight-resident mode.")
        if symm_max_rows > 0 and int(cp_val) > symm_max_rows:
            raise ValueError(
                f"Cannot set `chunked_prefill_size={cp_val}` above boot-allocated symmetric multicast buffer `max_rows={symm_max_rows}` "
                f"in weight-resident mode (re-allocating symmetric P2P heap mid-flight is unsafe); choose 0 < chunked_prefill_size <= {symm_max_rows}."
            )
    if (
        "chunked_prefill_size" in updates
        and "max_prefill_tokens" not in updates
        and isinstance(updates["chunked_prefill_size"], int)
        and hasattr(scheduler, "max_prefill_tokens")
        and int(updates["chunked_prefill_size"]) > int(getattr(scheduler, "max_prefill_tokens") or 0)
    ):
        updates["max_prefill_tokens"] = int(updates["chunked_prefill_size"])

    applied: Dict[str, Any] = {}
    ctx_overrides: Dict[str, Any] = {}
    ctx_prev: Dict[str, Any] = {}
    previous_graph_change = bool((_ACTIVE_BACKUP or {}).get('graph_recaptured'))
    restorers: List[Callable[[], None]] = list((_ACTIVE_BACKUP or {}).get('restorers') or [])
    _ACTIVE_BACKUP = {'type': 'hot_sched', 'restorers': restorers,
                      'graph_recaptured': previous_graph_change}

    pool_info: Dict[str, Any] = {}
    if "max_running_requests" in updates and updates["max_running_requests"] is not None:
        pool_info = _expand_req_pool_if_needed(scheduler, mr, int(updates["max_running_requests"]), restorers=restorers)

    resolved_now = _resolved_runtime_launch()

    for k, v in updates.items():
        if hasattr(scheduler, k):
            prev_v = getattr(scheduler, k)
            setattr(scheduler, k, v)
            applied[k] = v

            def _restore_s(s=scheduler, attr=k, pv=prev_v) -> None:
                setattr(s, attr, pv)

            restorers.append(_restore_s)
        if mr is not None and hasattr(mr, k) and k in ("max_running_requests",):
            prev_mr_v = getattr(mr, k)
            setattr(mr, k, v)

            def _restore_mr(obj=mr, attr=k, pv=prev_mr_v) -> None:
                setattr(obj, attr, pv)

            restorers.append(_restore_mr)
        if sa is not None and hasattr(sa, k):
            prev_sa = getattr(sa, k)
            try:
                setattr(sa, k, v)

                def _restore_sa(obj=sa, attr=k, pv=prev_sa) -> None:
                    setattr(obj, attr, pv)

                restorers.append(_restore_sa)
            except AttributeError:
                pass
            ctx_overrides[k] = v
            ctx_prev[k] = resolved_now.get(k, prev_sa)
            applied[k] = v
        elif k in resolved_now:
            ctx_overrides[k] = v
            ctx_prev[k] = resolved_now[k]
            applied[k] = v

    cg_changed = _mutate_live_cuda_graph_config_in_place(updates, restorers)

    if ctx_overrides:
        try:
            from sglang.srt.runtime_context import get_context

            ctx = get_context()
            valid_ctx_overrides = {}
            valid_ctx_prev = {}
            for ck, cv in ctx_overrides.items():
                try:
                    ctx.override(source="update_server_args", **{ck: cv})
                    valid_ctx_overrides[ck] = cv
                    if ck in ctx_prev:
                        valid_ctx_prev[ck] = ctx_prev[ck]
                    applied[ck] = updates.get(ck, applied.get(ck, True))
                except Exception as ov_exc:
                    if not any(msg in str(ov_exc) for msg in ("not projected on", "unknown config field")):
                        if ck not in ("cuda_graph_max_bs", "cuda_graph_bs"):
                            raise
            if valid_ctx_prev:
                def _restore_ctx(c=ctx, prev_map=dict(valid_ctx_prev)) -> None:
                    c.override(source="update_server_args", **prev_map)

                restorers.append(_restore_ctx)
        except Exception as exc:
            raise RuntimeError(f'Runtime configuration override failed: {exc}') from exc

    # Live rebuild derived Scheduler components (`SchedulePolicy`, `PrefillDelayer`, `is_mixed_chunk`, `attn_backend.num_kv_splits`)
    policy_keys = {
        "schedule_policy", "enable_prefill_delayer", "prefill_delayer_max_delay_passes",
        "prefill_delayer_token_usage_low_watermark", "enable_priority_scheduling",
        "disable_priority_preemption", "schedule_low_priority_values_first",
    }
    if (set(updates) & policy_keys) and hasattr(scheduler, "init_schedule_policy"):
        old_policy = getattr(scheduler, "policy", None)
        old_delayer = getattr(scheduler, "prefill_delayer", None)
        old_preempt = getattr(scheduler, "enable_priority_preemption", False)
        scheduler.init_schedule_policy()

        def _restore_policy(s=scheduler, op=old_policy, od=old_delayer, opr=old_preempt) -> None:
            s.policy = op
            s.prefill_delayer = od
            s.enable_priority_preemption = opr

        restorers.append(_restore_policy)

    if ("enable_mixed_chunk" in updates or "chunked_prefill_size" in updates) and hasattr(scheduler, "is_mixed_chunk"):
        old_mc = scheduler.is_mixed_chunk
        try:
            from sglang.srt.runtime_context import get_schedule
            en_mc = bool(updates.get("enable_mixed_chunk", get_schedule().enable_mixed_chunk))
        except Exception:
            en_mc = bool(updates.get("enable_mixed_chunk", old_mc))
        scheduler.is_mixed_chunk = bool(getattr(scheduler, "chunked_prefill_size", None) is not None and en_mc)

        def _restore_mc(s=scheduler, prev_mc=old_mc) -> None:
            s.is_mixed_chunk = prev_mc

        restorers.append(_restore_mc)

    if "triton_attention_num_kv_splits" in updates and mr is not None:
        attn_b = getattr(mr, "attn_backend", None)
        if attn_b is not None and hasattr(attn_b, "num_kv_splits"):
            old_splits = getattr(attn_b, "num_kv_splits")
            setattr(attn_b, "num_kv_splits", updates["triton_attention_num_kv_splits"])
            applied["triton_attention_num_kv_splits"] = updates["triton_attention_num_kv_splits"]

            def _restore_splits(ab=attn_b, pv=old_splits) -> None:
                setattr(ab, "num_kv_splits", pv)

            restorers.append(_restore_splits)

    # Live In-Process Attention & Linear-Attention Backend Hot-Reconfiguration (0s weight reload!)
    hot_attn_keys = {
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
        "linear_attn_backend",
        "linear_attn_prefill_backend",
        "linear_attn_decode_backend",
        "linear_attn_verify_backend",
    }
    attn_backend_rebuilt = False
    if (set(updates) & hot_attn_keys) and mr is not None and hasattr(mr, "init_attention_backends"):
        # Release existing CUDA graph references before re-binding attention backends
        try:
            from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
                drop_elastic_cuda_graph_state,
            )
            eager_r = getattr(mr, "eager_runner", None)
            for attr_r in ("prefill_cuda_graph_runner", "decode_cuda_graph_runner"):
                cur_r = getattr(mr, attr_r, None)
                if cur_r is not None and cur_r is not eager_r:
                    drop_elastic_cuda_graph_state(decode_runner=cur_r, eager_runner=eager_r)
            mr.prefill_cuda_graph_runner = eager_r
            mr.decode_cuda_graph_runner = None
        except Exception:
            pass

        runners_to_rebuild = [mr]
        dw_mr = getattr(getattr(scheduler, "draft_worker", None), "model_runner", None)
        if dw_mr is not None and dw_mr is not mr and hasattr(dw_mr, "init_attention_backends"):
            runners_to_rebuild.append(dw_mr)

        saved_runner_attn = []
        for r_obj in runners_to_rebuild:
            saved_runner_attn.append((
                r_obj,
                getattr(r_obj, "attn_backend", None),
                getattr(r_obj, "decode_attn_backend", None),
                getattr(r_obj, "decode_attn_backend_group", None),
                getattr(r_obj, "prefill_attention_backend_str", None),
                getattr(r_obj, "decode_attention_backend_str", None),
                getattr(r_obj, "linear_attn_backends", None),
            ))
        for r_obj in runners_to_rebuild:
            r_obj.init_attention_backends()
        attn_backend_rebuilt = True
        for ak in (set(updates) & hot_attn_keys):
            applied[ak] = updates[ak]

        def _restore_attn_backends(snaps=saved_runner_attn) -> None:
            for r_obj, o_ab, o_dab, o_grp, o_pstr, o_dstr, o_lin in snaps:
                r_obj.attn_backend = o_ab
                r_obj.decode_attn_backend = o_dab
                r_obj.decode_attn_backend_group = o_grp
                r_obj.prefill_attention_backend_str = o_pstr
                r_obj.decode_attention_backend_str = o_dstr
                if o_lin is not None:
                    r_obj.linear_attn_backends = o_lin
                kv_tr = getattr(r_obj, "kv_index_translator", None)
                if kv_tr is not None and hasattr(kv_tr, "bind_and_verify_backends"):
                    try:
                        kv_tr.bind_and_verify_backends([o_ab, o_dab])
                    except Exception:
                        pass

        restorers.append(_restore_attn_backends)

    previous_graph_change = bool((_ACTIVE_BACKUP or {}).get("graph_recaptured"))
    combined_restorers = restorers
    _ACTIVE_BACKUP = {"type": "hot_sched", "restorers": combined_restorers,
                      "graph_recaptured": previous_graph_change}
    global _GRAPH_DIRTY
    graph_recaptured = False
    want_recap = bool(cmd.get("recapture_decode_graph", False)) or cg_changed or attn_backend_rebuilt
    want_prefill_recap = attn_backend_rebuilt or any(
        k in updates for k in ("disable_prefill_cuda_graph", "cuda_graph_backend_prefill", "cuda_graph_max_bs_prefill", "cuda_graph_bs_prefill", "disable_cuda_graph")
    )
    if want_recap or _GRAPH_DIRTY:
        recapture_all = _GRAPH_DIRTY or want_prefill_recap
        _ACTIVE_BACKUP['graph_recaptured'] = True
        _GRAPH_DIRTY = True
        graph_recaptured = (
            _call_recapture_all(mr, scheduler)
            if recapture_all
            else _call_recapture_decode(mr, scheduler)
        )
        _GRAPH_DIRTY = False

    _ACTIVE_BACKUP = {
        "type": "hot_sched",
        "restorers": combined_restorers,
        "graph_recaptured": bool(want_recap and graph_recaptured) or bool((_ACTIVE_BACKUP or {}).get("graph_recaptured")),
    }
    return {
        "ok": True,
        "applied": applied,
        "pool_expansion": pool_info,
        "graph_recaptured": graph_recaptured,
        "graph_stages_recaptured": list(_LAST_GRAPH_STAGES) if graph_recaptured else [],
        "elapsed_s": round(time.monotonic() - t0, 4),
    }


def _revert_active(scheduler: Any, *, recapture: bool = True) -> Dict[str, Any]:
    global _ACTIVE_BACKUP, _GRAPH_DIRTY
    t0 = time.monotonic()
    if not _ACTIVE_BACKUP:
        return {"ok": not _GRAPH_DIRTY, "reverted": False,
                "recovery_required": _GRAPH_DIRTY, "elapsed_s": 0.0}
    bk = _ACTIVE_BACKUP
    _ACTIVE_BACKUP = None
    errors = []
    for fn in reversed(bk.get("restorers") or []):
        try:
            fn()
        except Exception as exc:
            errors.append(str(exc))
    if bk.get("graph_recaptured"):
        # A rejected graph must never serve the next diagnostic or candidate.
        # On an asymmetric rank failure, avoid entering a new collective here;
        # the controller must recover the whole owned engine instead.
        _GRAPH_DIRTY = True
        if recapture and not errors:
            mr = getattr(getattr(scheduler, 'tp_worker', None), 'model_runner', None)
            try:
                _call_recapture_all(mr, scheduler)
                _GRAPH_DIRTY = False
            except Exception as exc:
                errors.append(str(exc))
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            elif hasattr(torch_mod, "npu") and torch_mod.npu.is_available():
                torch_mod.npu.empty_cache()
    except Exception:
        pass
    return {"ok": not errors and not _GRAPH_DIRTY, "reverted": not errors and not _GRAPH_DIRTY,
            "recovery_required": bool(errors or _GRAPH_DIRTY), "error": "; ".join(errors),
            "elapsed_s": round(time.monotonic() - t0, 3)}


def _handle_orsi_command(controller: Any, cmd: Dict[str, Any]) -> bool:
    global _ACTIVE_BACKUP, _GRAPH_DIRTY
    action = str(cmd.get("action") or "")
    scheduler = controller.scheduler
    try:
        expected=os.environ.get('OPEN_RSI_ENGINE_GENERATION','')
        if action!='ping' and expected and cmd.get('generation')!=expected:
            _write_rank0_status(cmd,{'ok':False,'error':'Engine generation mismatch'})
            return False
        if action == "ping":
            mr = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
            res = {
                "ok": True,
                "hook_active": True,
                "run_dir": os.environ.get("OPEN_RSI_V12_CMD_DIR", ""),
                "generation":os.environ.get('OPEN_RSI_ENGINE_GENERATION',''),
                "resolved_launch": _resolved_runtime_launch(),
                "execution_capabilities": _execution_capabilities(scheduler),
                "resident_buffer_rows": _resident_buffer_rows(),
                "weight_gb": round(float(getattr(mr, "weight_load_mem_usage", 0.0) or 0.0), 2),
                "decode_graph_captured": bool(getattr(mr, "decode_cuda_graph_captured", False)),
            }
            _write_rank0_status(cmd, res)
            return True
        if action == 'operator_probe':
            from orsi_operator_probe import execute_operator_probe
            mr=getattr(getattr(scheduler,'tp_worker',None),'model_runner',None)
            device=str(mr.device)
            if ':' not in device and getattr(mr,'gpu_id',None) is not None:device+=f':{mr.gpu_id}'
            result=execute_operator_probe(cmd['spec'],device,
                pathlib.Path(os.environ['OPEN_RSI_V12_CMD_DIR'])/'operator_probe_sources')
            result['reported_rank_scope']='TP rank0; all dispatched worker ranks execute the diagnostic'
            result['probe_id']=cmd['probe_id']
            artifact=pathlib.Path(os.environ['OPEN_RSI_V12_CMD_DIR'])/f"operator_probe_{cmd['probe_id']}.{os.getpid()}.json"
            temporary=artifact.with_suffix('.tmp');temporary.write_text(json.dumps(result));temporary.replace(artifact)
            _write_rank0_status(cmd,result)
            return not result.get('recovery_required',False)
        if action == "hot_code":
            _CALL_COUNTS.clear()
            _EAGER_CALL_COUNTS.clear()
            res = _apply_hot_code(scheduler, cmd)
            _write_rank0_status(cmd, res)
            return True
        if action == "hot_sched":
            res = _apply_hot_sched(scheduler, cmd)
            _write_rank0_status(cmd, res)
            return True
        if action == "reset_stats":
            for k_c in list(_EAGER_CALL_COUNTS.keys()):
                _EAGER_CALL_COUNTS[k_c] = 0
            _write_rank0_status(cmd, {"ok": True})
            return True
        if action == "freeze_stats":
            _disable_call_counters()
            _write_rank0_status(cmd, _collect_runtime_stats(scheduler))
            return True
        if action == "get_stats":
            _write_rank0_status(cmd, _collect_runtime_stats(scheduler))
            return True
        if action == "revert":
            _CALL_COUNTS.clear()
            _EAGER_CALL_COUNTS.clear()
            res = _revert_active(scheduler)
            _write_rank0_status(cmd, res)
            return bool(res['ok'])
        if action == "commit":
            if _GRAPH_DIRTY:
                raise RuntimeError('Cannot commit while CUDA graphs require recovery')
            _ACTIVE_BACKUP = None
            _GRAPH_DIRTY = False
            _write_rank0_status(cmd, {"ok": True, "committed": True})
            return True
        _write_rank0_status(cmd, {"ok": False, "error": f"Unknown action: {action}"})
        return False
    except _ColdImportRequiredError as exc:
        _write_rank0_status(cmd, {
            "ok": False,
            "recovery_required": False,
            "server_untouched": True,
            "needs_cold_restart": True,
            "error": f"{type(exc).__name__}: {exc}",
        })
        return False
    except Exception as exc:
        tb = traceback.format_exc()[-1800:]
        try:
            _revert_active(scheduler, recapture=False)
        except Exception:
            pass
        _write_rank0_status(cmd, {"ok": False, "recovery_required": True,
                                 "error": f"{type(exc).__name__}: {exc}", "traceback": tb})
        return False


def _patch_internal_state_module(_is_mod: Any) -> None:
    if getattr(_is_mod, "_orsi_v12_patched", False):
        return
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput

    orig_set = _is_mod.SchedulerInternalStateController.set_internal_state

    def _patched_set_internal_state(self: Any, recv_req: Any) -> Any:
        req_dict = getattr(recv_req, "server_args", None)
        if isinstance(req_dict, dict):
            if "__orsi_cmd_nonce__" in req_dict:
                nonce = int(req_dict["__orsi_cmd_nonce__"])
                cmd_dir = os.environ.get("OPEN_RSI_V12_CMD_DIR") or "."
                cmd_fp = os.path.join(cmd_dir, f"orsi_cmd_{nonce}.json")
                with open(cmd_fp, "r", encoding="utf-8") as f:
                    cmd_obj = json.load(f)
                ok = _handle_orsi_command(self, cmd_obj)
                return SetInternalStateReqOutput(updated=bool(ok))
            if "__orsi_cmd__" in req_dict:
                ok = _handle_orsi_command(self, req_dict["__orsi_cmd__"])
                return SetInternalStateReqOutput(updated=bool(ok))
        return orig_set(self, recv_req)

    _is_mod.SchedulerInternalStateController.set_internal_state = _patched_set_internal_state
    _is_mod._orsi_v12_patched = True


class _LazyInternalStatePostImportFinder:
    """Zero-overhead lazy import hook so `sitecustomize.py` never imports torch/sglang early."""

    TARGET = "sglang.srt.managers.scheduler_components.internal_state"

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != self.TARGET:
            return None
        # Temporarily remove self to delegate spec lookup to standard finders
        idx = sys.meta_path.index(self)
        sys.meta_path.pop(idx)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            sys.meta_path.insert(idx, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def _wrapped_exec(module: Any) -> None:
            orig_exec(module)
            try:
                _patch_internal_state_module(module)
                _record_installation(True)
            except Exception:
                _record_installation(False, traceback.format_exc())

        spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
        return spec


def install_sglang_hot_hook() -> None:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED or os.environ.get("OPEN_RSI_V12_HOT_HOOK") != "1":
        return
    target_mod = sys.modules.get(_LazyInternalStatePostImportFinder.TARGET)
    if target_mod is not None:
        try:
            _patch_internal_state_module(target_mod)
            _record_installation(True)
        except Exception:
            _record_installation(False, traceback.format_exc())
    else:
        sys.meta_path.insert(0, _LazyInternalStatePostImportFinder())
    _HOOK_INSTALLED = True
