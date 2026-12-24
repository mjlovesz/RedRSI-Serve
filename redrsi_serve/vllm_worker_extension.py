"""Native vLLM & vLLM-Ascend worker inspection and safe out-of-graph Python hot-swap extension."""
import ast
import contextlib
import enum
import importlib
import inspect
import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

# The worker runs from hook_site, which may have no RedRSI package on its path.
# Bind all actions to one module so apply, statistics and rollback share counters.
if __package__:
    from . import sglang_hot_hook as _hook
else:
    import sglang_hot_hook as _hook

_ColdImportRequiredError = _hook._ColdImportRequiredError
_CALL_COUNTS = _hook._CALL_COUNTS
_EAGER_CALL_COUNTS = _hook._EAGER_CALL_COUNTS

_VLLM_ACTIVE_RESTORERS: List[Callable[[], None]] = []
_VLLM_GRAPH_RECAPTURED_DIRTY: bool = False


def _method_edits(before, after):
    """Find changed methods without replacing unrelated live backend overrides."""
    def classes(source):
        return {n.name: n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)}

    def methods(cls):
        result = {}
        other = []
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result.setdefault(node.name, []).append(ast.dump(node))
            else:
                other.append(node)
        cls.body = other
        return result, ast.dump(cls)

    original = classes(before)
    edits = {}
    for name, cls in classes(after).items():
        if name not in original:
            raise _ColdImportRequiredError(f"New class requires a cold import: {name}")
        old, old_header = methods(original[name])
        new, new_header = methods(cls)
        if old_header != new_header or old.keys() - new.keys():
            raise _ColdImportRequiredError(f"Class structure changed: {name}")
        edits[name] = {k for k, v in new.items() if v != old.get(k)}
    return edits


def _ascend_override(mod, changed):
    """A base method replaced at startup is not the live Ascend entry point."""
    if not mod.__name__.startswith("vllm."):
        return None
    for cls_name, names in changed.items():
        cls = vars(mod).get(cls_name)
        if not inspect.isclass(cls):
            continue
        for name in sorted(names):
            fn = vars(cls).get(name)
            if isinstance(fn, (classmethod, staticmethod)):
                fn = fn.__func__
            if inspect.isfunction(fn) and (fn.__module__ or "").startswith("vllm_ascend."):
                return f"{cls_name}.{name} is overridden at startup. Edit {fn.__module__}.{fn.__qualname__} instead"
    return None


def _ascend_method_aliases(fn, name):
    """Find direct class aliases installed by Ascend's worker patches, by identity."""
    if not inspect.isfunction(fn) or not (fn.__module__ or "").startswith("vllm_ascend."):
        return
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("vllm.") or not inspect.ismodule(mod):
            continue
        for cls in list(vars(mod).values()):
            if (inspect.isclass(cls) and cls.__module__ == mod_name
                    and vars(cls).get(name) is fn):
                yield cls


def _bind_live_class(method, staged, live):
    """Zero-argument super() must use the resident class, not the exec copy."""
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    seen = set()
    while inspect.isfunction(method) and method not in seen:
        seen.add(method)
        for key, cell in zip(method.__code__.co_freevars, method.__closure__ or ()):
            if key == "__class__" and cell.cell_contents is staged:
                cell.cell_contents = live
        method = getattr(method, "__wrapped__", None)


def _rebind_cached_methods(model, methods, restorers):
    """CustomOp caches a bound method on each instance at construction."""
    cached = []
    if not methods or not hasattr(model, "modules"):
        return cached
    replacements = {old: (fn, tag) for old, fn, tag in methods.values() if inspect.isfunction(old)}
    for m in model.modules():
        bound = vars(m).get("_forward_method")
        if not inspect.ismethod(bound) or bound.__self__ is not m or bound.__func__ not in replacements:
            continue
        fn, tag = replacements[bound.__func__]
        changed = getattr(type(m), fn.__name__, None)
        if getattr(changed, "__wrapped__", None) is not fn:
            raise _ColdImportRequiredError(f"Ambiguous cached implementation for {tag}")
        restorers.append(lambda m=m, old=bound: setattr(m, "_forward_method", old))
        m._forward_method = changed.__get__(m)
        cached.append((m, fn))
    return cached


def _freeze_cached_methods(runner):
    model = getattr(runner, "model", None)
    if hasattr(model, "modules"):
        for m in model.modules():
            bound = vars(m).get("_forward_method")
            if (inspect.ismethod(bound) and bound.__self__ is m
                    and getattr(bound.__func__, "_orsi_counted", False)):
                m._forward_method = bound.__func__.__wrapped__.__get__(m)


@contextlib.contextmanager
def _refresh_aot_forwards(runner, methods, cached, restorers, evidence):
    """Recompile changed vLLM AOT entry points before graph capture, keeping weights live."""
    model = getattr(runner, "model", None)
    if not methods or not hasattr(model, "modules"):
        yield []
        return
    # A compiled backbone can inline a child without ever invoking its Python
    # method during graph capture. Only invalidate owners of the edited methods.
    targets = []
    owners = set()
    for m in model.modules():
        if getattr(m, "aot_compiled_fn", None) is None or getattr(m, "do_not_compile", False):
            continue
        classes = {c for sub in m.modules() for c in type(sub).__mro__}
        affected = {key for key in methods if key[0] in classes}
        if not affected:
            continue
        owners.update(affected)
        entry = methods.get((type(m), "forward"))
        tag = entry[2] if entry else f"{type(m).__name__}.forward"
        targets.append((m, tag, entry is not None))
    if not targets:
        yield []
        return
    from unittest.mock import patch
    from vllm import envs
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.config import set_current_vllm_config
    from torch._dynamo.symbolic_convert import InliningInstructionTranslator

    fields = ("compiled", "first_compile", "_compiled_callable", "_compiled_bytecode",
              "aot_compiled_fn", "was_aot_compile_fn_loaded_from_disk",
              "_aot_compilation_path", "_aot_cache_dir")
    refreshed = []
    inlined = set()
    capture_calls = {}
    with contextlib.ExitStack() as stack:
        # The original AOT cache key can match a body-only edit. Never load or
        # publish a candidate artifact under the accepted model's cache key.
        stack.enter_context(patch.object(envs, "VLLM_DISABLE_COMPILE_CACHE", True))
        previous_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if previous_dir is None:
            stack.callback(os.environ.pop, "TORCHINDUCTOR_CACHE_DIR", None)
        else:
            stack.callback(os.environ.__setitem__, "TORCHINDUCTOR_CACHE_DIR", previous_dir)
        # Restore instrumentation after compilation. A trace by itself must
        # never count as a measured call or make an otherwise dead edit pass.
        codes = {}
        for cls, name in owners:
            _, fn, symbol = methods[cls, name]
            stack.enter_context(patch.object(cls, name, fn))
            codes[id(fn.__code__)] = symbol
        for instance, fn in cached:
            stack.enter_context(patch.object(instance, "_forward_method", fn.__get__(instance)))
        inline = InliningInstructionTranslator.inline_call_

        def observe_inline(tx, *args, **kwargs):
            result = inline(tx, *args, **kwargs)
            name = codes.get(id(tx.f_code))
            if name:
                inlined.add(name)
            return result

        stack.enter_context(patch.object(InliningInstructionTranslator, "inline_call_", observe_inline))
        for m, tag, direct in targets:
            if not isinstance(m, TorchCompileWithNoGuardsWrapper):
                raise _ColdImportRequiredError(f"Unsupported compiled forward: {tag}")
            state = {k: vars(m)[k] for k in fields if k in vars(m)}

            def restore(m=m, state=state):
                for k in fields:
                    vars(m).pop(k, None)
                vars(m).update(state)

            restorers.append(restore)
            cfg = m.vllm_config.compilation_config
            for key in ("cache_dir", "local_cache_dir"):
                stack.enter_context(patch.object(cfg, key, ""))
            stack.enter_context(patch.object(cfg, "traced_files", set(cfg.traced_files)))
            # Compile the uninstrumented method. Count real compiled calls,
            # never the Python tracing pass.
            capture_calls[id(m)] = 0
            m.aot_compiled_fn = None
            m.was_aot_compile_fn_loaded_from_disk = False
            with set_current_vllm_config(m.vllm_config):
                TorchCompileWithNoGuardsWrapper.__init__(
                    m, compile_prefix=m._compile_prefix, is_encoder=m._is_encoder)

            def compile_and_count(*args, compile_fn=m.aot_compile, owner=id(m), **kwargs):
                compiled = compile_fn(*args, **kwargs)

                def invoke(*a, **kw):
                    result = compiled(*a, **kw)
                    capture_calls[owner] += 1
                    return result

                invoke._orsi_compiled = compiled
                return invoke

            stack.enter_context(patch.object(m, "aot_compile", compile_and_count))
            refreshed.append(tag)
        # Match the Ascend V2 startup trace before entering the decode-only
        # capture stream. Tracing on the first small decode batch specializes
        # the wrong path for the dynamic backbone.
        if refreshed and type(runner).__module__.startswith("vllm_ascend.worker.v2."):
            from vllm_ascend.worker.v2.model_runner import override_mrv2_in_profile_run
            model_state = getattr(runner, "model_state", None)
            was_dummy = getattr(model_state, "kvpp_is_dummy_run", False)
            try:
                with override_mrv2_in_profile_run(True):
                    runner._dummy_run(runner.max_num_tokens, skip_attn=True, is_profile=True)
            except Exception:
                # V2 disables KV transfer for the dummy batch. A failed trace
                # skips its normal epilogue and can strand the next PD request.
                if hasattr(model_state, "kvpp_is_dummy_run"):
                    model_state.kvpp_is_dummy_run = was_dummy
                connector = getattr(runner, "kv_connector", None)
                if connector is not None:
                    connector.set_disabled(False)
                raise
            # A profiling pass alone is not evidence that the new graph used the edit.
            for owner in capture_calls:
                capture_calls[owner] = 0
        yield refreshed
        for m, tag, direct in targets:
            compiled = getattr(m.aot_compiled_fn, "_orsi_compiled", None)
            calls = capture_calls[id(m)]
            if compiled is None or not calls:
                raise _ColdImportRequiredError(f"No execution of refreshed AOT entry: {tag}")
            m.aot_compiled_fn = compiled
            evidence["aot_capture_calls"][tag] = evidence["aot_capture_calls"].get(tag, 0) + calls
            if direct:
                _CALL_COUNTS[tag] += calls
        evidence["aot_inlined"] = sorted(inlined)
        evidence["aot_covered"] = sorted({methods[k][2] for k in owners})


def _ir_body_edits(mod, before, after):
    """Allow body edits only. IrOp registration also creates permanent torch ops."""
    if "register_op" not in (before or "") and "register_op" not in after:
        return {}
    api = sys.modules.get("vllm.ir.op")
    if not before or not api or not mod or vars(mod).get("register_op") is not api.register_op:
        raise _ColdImportRequiredError("IR hot update requires the original source and live register_op")

    def definitions(src):
        result, registrations = {}, []
        for node in ast.parse(src).body:
            if isinstance(node, ast.ImportFrom) and any(a.name == "register_op" for a in node.names):
                registrations.append(ast.dump(node))
            if not isinstance(node, ast.FunctionDef):
                continue
            for deco in node.decorator_list:
                fn = deco.func if isinstance(deco, ast.Call) else deco
                if isinstance(fn, ast.Attribute) and fn.attr.startswith("register"):
                    registrations.append(ast.dump(node))
                if isinstance(fn, ast.Name) and fn.id == "register_op":
                    if len(node.decorator_list) != 1 or node.name in result:
                        raise _ColdImportRequiredError(f"Ambiguous IR registration: {node.name}")
                    body = tuple(map(ast.dump, node.body))
                    node.body = []
                    result[node.name] = (ast.dump(node), body)
        return result, registrations

    old, old_regs = definitions(before)
    new, new_regs = definitions(after)
    if old_regs != new_regs or old.keys() != new.keys() or any(old[k][0] != new[k][0] for k in old):
        raise _ColdImportRequiredError("IR registration or signature changed")
    targets = {}
    for name in old:
        if old[name] == new[name]:
            continue
        op = vars(mod).get(name)
        if not isinstance(op, api.IrOp) or api.IrOp.registry.get(op.name) is not op:
            raise _ColdImportRequiredError(f"Missing live IR registration: {name}")
        native = op.impls["native"].impl_fn
        if (native.__module__, native.__name__) != (mod.__name__, name):
            raise _ColdImportRequiredError(f"IR native implementation overridden: {name}")
        targets[name] = op
    return targets


def _exec_ir_update(code, namespace, targets, restorers, symbols):
    """Capture new implementations locally, preserving registry and dispatcher identity."""
    pending = {}

    def capture(fn=None, **kwargs):
        if fn is None:
            return capture
        name = fn.__name__
        if name not in targets or name in pending:
            raise _ColdImportRequiredError(f"Unexpected IR registration: {name}")
        pending[name] = fn
        return targets[name]

    register = namespace["register_op"]
    namespace["register_op"] = capture
    try:
        exec(code, namespace)
    finally:
        namespace["register_op"] = register
    if pending.keys() != targets.keys():
        raise _ColdImportRequiredError("IR update did not match live operators")
    for name, fn in pending.items():
        op = targets[name]
        impl = op.impls["native"]
        original, fake = impl.impl_fn, op._fake_fn
        tag = f"{namespace['__name__'].rsplit('.', 1)[-1]}:{name}"

        def restore(impl=impl, op=op, original=original, fake=fake):
            impl.impl_fn = original
            op._fake_fn = fake

        restorers.append(restore)
        impl.impl_fn = _hook._wrap_callable_with_counter(fn, tag)
        # Shape inference must neither count as execution nor override a custom fake.
        if fake is original:
            op._fake_fn = fn
        symbols.append(tag)


def _freeze_ir_counters():
    # The generic hook only visits module and class attributes, not IrOpImpl instances.
    api = sys.modules.get("vllm.ir.op")
    if api is not None and hasattr(api, "IrOp"):
        for op in list(api.IrOp.registry.values()):
            impl = op.impls.get("native")
            if impl is not None and getattr(impl.impl_fn, "_orsi_counted", False):
                impl.impl_fn = impl.impl_fn.__wrapped__


def _load_hot_hook_module():
    """Return a single canonical `sglang_hot_hook` module object across package/bare import paths."""
    mod = sys.modules.get("redrsi_serve.sglang_hot_hook") or sys.modules.get("sglang_hot_hook")
    if mod is None:
        try:
            mod = importlib.import_module("redrsi_serve.sglang_hot_hook")
        except ImportError:
            mod = importlib.import_module("sglang_hot_hook")
    sys.modules.setdefault("redrsi_serve.sglang_hot_hook", mod)
    sys.modules.setdefault("sglang_hot_hook", mod)
    return mod


_hook = _load_hot_hook_module()
_ColdImportRequiredError = _hook._ColdImportRequiredError
_CALL_COUNTS = _hook._CALL_COUNTS
_EAGER_CALL_COUNTS = _hook._EAGER_CALL_COUNTS



class RSIWorkerExtension:
    def _vllm_uses_captured_graphs(self) -> bool:
        if bool(getattr(getattr(self, "model_config", None), "enforce_eager", False)):
            return False
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "NONE") or "NONE").upper()
        return g_mode not in ("NONE", "0", "CUDAGRAPHMODE.NONE", "")

    def _clear_and_recapture_vllm_graphs(self) -> Tuple[bool, List[str]]:
        """Clear CUDAGraphWrapper / ACLGraphWrapper cached entries and recapture in-place (0s weight reload)."""
        if not self._vllm_uses_captured_graphs():
            return False, []
        runner = getattr(self, "model_runner", None)
        if runner is None or not hasattr(runner, "capture_model"):
            return False, []

        import gc

        # V2 keeps distinct pool handles in the target and MTP prefill/decode
        # managers. Clearing their graphs without rotating *all* handles can
        # leave a released pool attached to the next draft capture.
        managers = []
        encoder = getattr(getattr(runner, "model_state", None), "encoder_runner", None)
        for owner in (runner, getattr(runner, "speculator", None), encoder):
            for attr in ("cudagraph_manager", "aclgraph_manager", "graph_manager",
                         "prefill_cudagraph_manager", "decode_cudagraph_manager",
                         "encoder_cudagraph_manager"):
                mgr = getattr(owner, attr, None)
                if mgr is not None and all(mgr is not m for m in managers):
                    managers.append(mgr)
        npu = sys.modules.get("torch_npu.npu")
        if npu is not None and hasattr(npu, "synchronize"):
            npu.synchronize()
        cleared_wrappers = 0
        for mgr in managers:
            if callable(getattr(mgr, "release_graphs", None)):
                mgr.release_graphs()
                cleared_wrappers += 1
            else:
                for field in ("graphs", "concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                    cached = getattr(mgr, field, None)
                    if isinstance(cached, dict) and cached:
                        cached.clear()
                        cleared_wrappers += 1
        cg_mod = sys.modules.get("vllm.compilation.cuda_graph")
        if cg_mod is not None and hasattr(cg_mod, "CUDAGraphWrapper"):
            cls_cg = getattr(cg_mod, "CUDAGraphWrapper")
            if hasattr(cls_cg, "clear_all_graphs"):
                cls_cg.clear_all_graphs()
                cleared_wrappers += 1

        acg_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
        if acg_mod is not None and hasattr(acg_mod, "_acl_graph_wrappers"):
            for w in list(getattr(acg_mod, "_acl_graph_wrappers", ()) or ()):
                entries = getattr(w, "concrete_aclgraph_entries", None)
                if isinstance(entries, dict):
                    entries.clear()
                    w.first_run_finished = False
                    cleared_wrappers += 1

        for obj in gc.get_objects():
            t_name = type(obj).__name__
            if t_name in ("CUDAGraphWrapper", "ACLGraphWrapper"):
                for attr_n in ("concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                    d = getattr(obj, attr_n, None)
                    if isinstance(d, dict) and d:
                        d.clear()
                        cleared_wrappers += 1
                if hasattr(obj, "first_run_finished"):
                    try:
                        obj.first_run_finished = False
                    except Exception:
                        pass
            elif "cudagraphmanager" in t_name.lower() or "aclgraphmanager" in t_name.lower():
                d_g = getattr(obj, "graphs", None)
                if isinstance(d_g, dict) and d_g:
                    d_g.clear()
                    cleared_wrappers += 1

        # Critical for Ascend `torch_npu` (`NPUCachingAllocator`): freeing all previous NPUGraph instances
        # drops the C++ graph pool `use_count` to 0 and releases the pool handle. Allocate a fresh global
        # graph pool handle before `capture_model()` so `capture_pool(self.pool)` never hits `use_count > 0` assert!
        gc.collect()
        plat_mod = sys.modules.get("vllm.platforms")
        cur_plat = getattr(plat_mod, "current_platform", None) if plat_mod is not None else None
        if cur_plat is not None and hasattr(cur_plat, "graph_pool_handle"):
            if hasattr(cur_plat, "reset_global_graph_pool"):
                cur_plat.reset_global_graph_pool()
            else:
                cur_plat.__class__._global_graph_pool = None
            fresh_pool = cur_plat.get_global_graph_pool()
            for obj in managers + [x for x in gc.get_objects() if type(x).__name__ in (
                    "ACLGraphWrapper", "CUDAGraphWrapper", "BreakableCUDAGraphWrapper")]:
                for field in ("pool", "graph_pool"):
                    if getattr(obj, field, None) is not None:
                        setattr(obj, field, fresh_pool)

        runner.capture_model()
        g_mode = str(getattr(getattr(self, "compilation_config", None), "cudagraph_mode", "GRAPH"))
        return True, [f"vllm:{g_mode}(cleared={cleared_wrappers},managers={len(managers)})"]

    def _hot_code_vllm(self, command: Dict[str, Any]) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        _hh = _load_hot_hook_module()
        _CALL_COUNTS = _hh._CALL_COUNTS
        _ColdImportRequiredError = _hh._ColdImportRequiredError
        _EAGER_CALL_COUNTS = _hh._EAGER_CALL_COUNTS
        _changed_module_code = _hh._changed_module_code
        _wrap_callable_with_counter = _hh._wrap_callable_with_counter

        t0 = time.monotonic()
        restorers: List[Callable[[], None]] = []
        rebound_symbols: List[str] = []
        touched_classes: List[str] = []
        methods = {}
        evidence = {"aot_inlined": [], "aot_covered": [], "aot_capture_calls": {}}
        modules_payload = list(command.get("modules") or [])
        want_recapture = bool(command.get("recapture_decode_graph", True))

        # Check the entire transaction before touching counters, registries or graphs.
        prepared = []
        try:
            for entry in modules_payload:
                original = entry.get("original_source")
                changed = _method_edits(original, entry["new_source"]) if original is not None else {}
                mod = sys.modules.get(entry["module_name"])
                shadowed = _ascend_override(mod, changed) if mod is not None else None
                if shadowed:
                    return {"ok": False, "server_untouched": True, "recovery_required": False,
                            "inactive_target": True, "error": shadowed}
                ir_targets = {}
                if entry["module_name"].startswith("vllm.ir.ops."):
                    ir_targets = _ir_body_edits(mod, original, entry["new_source"])
                prepared.append((entry, changed, ir_targets))
        except _ColdImportRequiredError as exc:
            return {"ok": False, "server_untouched": True, "recovery_required": False,
                    "needs_cold_restart": True, "error": f"{type(exc).__name__}: {exc}"}
        except Exception as exc:
            return {"ok": False, "server_untouched": True, "recovery_required": False,
                    "error": f"{type(exc).__name__}: {exc}"}

        _CALL_COUNTS.clear()
        _EAGER_CALL_COUNTS.clear()
        importlib.invalidate_caches()
        # Make vLLM `@CustomOp.register(name)` / `@PluggableLayer.register(name)` idempotent during hot-rebind `exec`
        # so modifying a method inside a registered CustomOp subclass never fails with `AssertionError: Duplicate op name`.
        reg_patches: List[Tuple[Any, str, Any]] = []
        custom_op_mod = sys.modules.get("vllm.model_executor.custom_op")
        if custom_op_mod is not None:
            for reg_cls_name in ("CustomOp", "PluggableLayer"):
                reg_cls = getattr(custom_op_mod, reg_cls_name, None)
                orig_reg_fn = getattr(reg_cls, "__dict__", {}).get("register") if reg_cls is not None else None
                op_reg_dict = getattr(reg_cls, "op_registry", getattr(custom_op_mod, "op_registry", None))
                if reg_cls is not None and orig_reg_fn is not None and isinstance(op_reg_dict, dict):
                    orig_bound = reg_cls.register

                    def _idempotent_register(name: str, *args, _orig=orig_bound, _d=op_reg_dict, **kwargs):
                        if name in _d:
                            def preserve_registration(subcls):
                                old = _d[name]
                                if (old.__module__, old.__qualname__) != (subcls.__module__, subcls.__qualname__):
                                    raise _ColdImportRequiredError(f"Conflicting operator registration: {name}")
                                return subcls
                            return preserve_registration
                        return _orig(name, *args, **kwargs)

                    setattr(reg_cls, "register", staticmethod(_idempotent_register))
                    reg_patches.append((reg_cls, "register", orig_reg_fn))

        try:
            for m_entry, changed, ir_targets in prepared:
                mod_name = str(m_entry["module_name"])
                new_source = str(m_entry["new_source"])
                mod = sys.modules.get(mod_name)
                if mod is None:
                    mod = importlib.import_module(mod_name)
                file_path = getattr(mod, "__file__", mod_name) or mod_name
                old_mod_dict = dict(mod.__dict__)
                exec_ns = dict(mod.__dict__)
                original_source = m_entry.get("original_source")
                code_obj = (
                    _changed_module_code(original_source, new_source, file_path)
                    if original_source is not None
                    else compile(new_source, file_path, "exec")
                )
                if ir_targets:
                    _exec_ir_update(code_obj, exec_ns, ir_targets, restorers, rebound_symbols)
                else:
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
                        cls_full = f"{mod_name}.{name}"
                        for attr_k, attr_v in new_val.__dict__.items():
                            if name in changed and attr_k not in changed[name]:
                                continue
                            if attr_k in ("__dict__", "__weakref__", "__doc__", "__module__", "__annotations__", "__slots__"):
                                continue
                            had_attr = attr_k in old_val.__dict__
                            prev_attr = old_val.__dict__.get(attr_k)
                            if prev_attr is attr_v:
                                continue
                            _bind_live_class(attr_v, new_val, old_val)
                            sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}.{attr_k}"
                            wrapped_attr = _wrap_callable_with_counter(attr_v, sym_tag)
                            try:
                                setattr(old_val, attr_k, wrapped_attr)
                            except (AttributeError, TypeError):
                                continue
                            rebound_symbols.append(sym_tag)
                            if inspect.isfunction(attr_v):
                                methods[old_val, attr_k] = (prev_attr, attr_v, sym_tag)
                            touched_classes.append(cls_full)

                            def _restore_cls(c=old_val, k=attr_k, had=had_attr, pv=prev_attr) -> None:
                                if had:
                                    setattr(c, k, pv)
                                else:
                                    try:
                                        delattr(c, k)
                                    except AttributeError:
                                        pass

                            restorers.append(_restore_cls)
                            if mod_name.startswith("vllm_ascend."):
                                for alias in _ascend_method_aliases(prev_attr, attr_k):
                                    setattr(alias, attr_k, wrapped_attr)
                                    if inspect.isfunction(attr_v):
                                        methods[alias, attr_k] = (prev_attr, attr_v, sym_tag)
                                    restorers.append(lambda c=alias, k=attr_k, v=prev_attr: setattr(c, k, v))
                                    touched_classes.append(f"{alias.__module__}.{alias.__qualname__}")
                        continue

                    sym_tag = f"{mod_name.rsplit('.', 1)[-1]}:{name}"
                    bound_val = _wrap_callable_with_counter(new_val, sym_tag)
                    mod.__dict__[name] = bound_val
                    rebound_symbols.append(sym_tag)

                    def _restore_mod(m=mod, k=name, ov=old_val) -> None:
                        if ov is inspect.Parameter.empty:
                            m.__dict__.pop(k, None)
                        else:
                            m.__dict__[k] = ov

                    restorers.append(_restore_mod)
                    if old_val is not inspect.Parameter.empty and (callable(old_val) or hasattr(old_val, "run")):
                        for sm_name, sm_obj in list(sys.modules.items()):
                            if sm_obj is None or sm_obj is mod or not sm_name.startswith(("vllm", "sglang")):
                                continue
                            sm_dict = getattr(sm_obj, "__dict__", None)
                            if isinstance(sm_dict, dict) and sm_dict.get(name) is old_val:
                                sm_dict[name] = bound_val

                                def _restore_alias(td=sm_dict, k=name, ov=old_val) -> None:
                                    td[k] = ov

                                restorers.append(_restore_alias)

            runner = getattr(self, "model_runner", None)
            cached = _rebind_cached_methods(getattr(runner, "model", None), methods, restorers)
            graph_recaptured = False
            graph_stages: List[str] = []
            aot_refreshed = []
            if want_recapture and self._vllm_uses_captured_graphs():
                with _refresh_aot_forwards(runner, methods, cached, restorers, evidence) as aot_refreshed:
                    _VLLM_GRAPH_RECAPTURED_DIRTY = True
                    graph_recaptured, graph_stages = self._clear_and_recapture_vllm_graphs()
                    _VLLM_GRAPH_RECAPTURED_DIRTY = graph_recaptured

                # Distinguish VLLM_COMPILE FX-inlined active layer vs genuine dead branch:
                # If an instantiated `nn.Module` class in `runner.model` was modified, `capture_model()` ran
                # dummy forwards, yet `_CALL_COUNTS` is still 0 while `VLLM_COMPILE` is active, FX traced the old bytecode!
                comp_mode = getattr(getattr(self, "compilation_config", None), "mode", 0)
                comp_active = str(comp_mode) not in ("0", "NONE", "CompilationMode.NONE", "")
                if (
                    comp_active
                    and rebound_symbols
                    and touched_classes
                    and all(_CALL_COUNTS.get(s, 0) == 0 for s in rebound_symbols)
                ):
                    model = getattr(getattr(self, "model_runner", None), "model", None)
                    live_cls_names = set()
                    if model is not None and hasattr(model, "modules"):
                        for sub_m in model.modules():
                            c = type(sub_m)
                            live_cls_names.add(f"{c.__module__}.{c.__qualname__}")
                            live_cls_names.add(c.__name__)
                    # For a rebuilt owner, a child may be used only by eager
                    # Prefill. Let the joint runtime probe decide coverage.
                    rebuilt = set(evidence["aot_covered"])
                    active = {tag for (cls, _), (_, _, tag) in methods.items()
                              if f"{cls.__module__}.{cls.__qualname__}" in live_cls_names}
                    if (not active or active - rebuilt) and any(
                            tc in live_cls_names or tc.rsplit(".", 1)[-1] in live_cls_names for tc in touched_classes):
                        for fn in reversed(restorers):
                            try:
                                fn()
                            except Exception:
                                pass
                        self._clear_and_recapture_vllm_graphs()
                        _VLLM_GRAPH_RECAPTURED_DIRTY = False
                        _CALL_COUNTS.clear()
                        _EAGER_CALL_COUNTS.clear()
                        return {
                            "ok": False,
                            "server_untouched": True,
                            "needs_cold_restart": True,
                            "recovery_required": False,
                            "error": (
                                f"Modified symbol(s) {rebound_symbols[:4]} belong to an FX-inlined VLLM_COMPILE subgraph; "
                                "reverted cleanly in-place for cached reload"
                            ),
                        }
        except _ColdImportRequiredError as exc:
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            if _VLLM_GRAPH_RECAPTURED_DIRTY:
                try:
                    self._clear_and_recapture_vllm_graphs()
                    _VLLM_GRAPH_RECAPTURED_DIRTY = False
                except Exception as rollback_error:
                    return {"ok": False, "recovery_required": True, "server_untouched": False,
                            "error": f"AOT rollback failed: {rollback_error}"}
            return {
                "ok": False,
                "server_untouched": True,
                "needs_cold_restart": True,
                "recovery_required": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        except Exception as exc:
            for fn in reversed(restorers):
                try:
                    fn()
                except Exception:
                    pass
            if _VLLM_GRAPH_RECAPTURED_DIRTY:
                try:
                    self._clear_and_recapture_vllm_graphs()
                    _VLLM_GRAPH_RECAPTURED_DIRTY = False
                except Exception:
                    pass
            return {
                "ok": False,
                "recovery_required": True,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:],
            }
        finally:
            for r_cls, r_attr, r_orig in reversed(reg_patches):
                try:
                    setattr(r_cls, r_attr, r_orig)
                except Exception:
                    pass

        _VLLM_ACTIVE_RESTORERS = list(_VLLM_ACTIVE_RESTORERS) + restorers
        return {
            "ok": True,
            "rebound_symbols": rebound_symbols[:30],
            "graph_recaptured": graph_recaptured,
            "aot_refreshed": aot_refreshed,
            "cached_bindings": len(cached),
            **evidence,
            "graph_stages_recaptured": graph_stages,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def _revert_vllm(self) -> Dict[str, Any]:
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        _hh = _load_hot_hook_module()
        _hh._CALL_COUNTS.clear()
        _hh._EAGER_CALL_COUNTS.clear()
        errs: List[str] = []
        for fn in reversed(_VLLM_ACTIVE_RESTORERS):
            try:
                fn()
            except Exception as exc:
                errs.append(str(exc))
        _VLLM_ACTIVE_RESTORERS = []
        if _VLLM_GRAPH_RECAPTURED_DIRTY:
            try:
                self._clear_and_recapture_vllm_graphs()
                _VLLM_GRAPH_RECAPTURED_DIRTY = False
            except Exception as exc:
                errs.append(f"graph_revert: {exc}")
        return {"ok": not errs, "errors": errs}

    def orsi_control(self, serialized):
        global _VLLM_ACTIVE_RESTORERS, _VLLM_GRAPH_RECAPTURED_DIRTY
        command = json.loads(serialized)
        root = os.environ.get("OPEN_RSI_V12_CMD_DIR", "")
        if not root or command.get("run_dir") != root:
            raise ValueError("Worker belongs to a different experiment generation")
        generation = os.environ.get("OPEN_RSI_ENGINE_GENERATION", "")
        if not generation or command.get("generation") != generation:
            raise ValueError("Worker process generation mismatch")

        action = command.get("action")
        if action == "profile_detach":
            self.profiler = None
            return {"ok": True, "run_dir": root, "rank": int(self.rank),
                    "dp_rank": int(getattr(self.parallel_config, "data_parallel_rank", 0))}
        if action == "operator_probe":
            from orsi_operator_probe import execute_operator_probe
            result = execute_operator_probe(command["spec"], str(self.device), pathlib.Path(root) / "operator_probe_sources")
            result.update(rank=int(self.rank), dp_rank=int(getattr(self.parallel_config, "data_parallel_rank", 0)))
            return result
        if action == "hot_code":
            return self._hot_code_vllm(command)
        if action == "revert":
            return self._revert_vllm()
        if action == "reset_stats":
            _hh = _load_hot_hook_module()
            for k in list(_hh._EAGER_CALL_COUNTS.keys()):
                _hh._EAGER_CALL_COUNTS[k] = 0
            return {"ok": True}
        if action == "freeze_stats":
            _freeze_cached_methods(getattr(self, "model_runner", None))
            _freeze_ir_counters()
            _hh = _load_hot_hook_module()
            _hh._disable_call_counters()
            return {"ok": True, "call_counts": dict(_hh._CALL_COUNTS), "eager_call_counts": dict(_hh._EAGER_CALL_COUNTS)}
        if action == "get_stats":
            _hh = _load_hot_hook_module()
            _CALL_COUNTS, _EAGER_CALL_COUNTS = _hh._CALL_COUNTS, _hh._EAGER_CALL_COUNTS
            mem_gb = 0.0
            torch = sys.modules.get("torch")
            try:
                if torch is not None:
                    if hasattr(torch, "npu") and torch.npu.is_available():
                        mem_gb = round(float(torch.npu.memory_allocated()) / (1024 ** 3), 2)
                    elif hasattr(torch, "cuda") and torch.cuda.is_available():
                        mem_gb = round(float(torch.cuda.memory_allocated()) / (1024 ** 3), 2)
            except Exception:
                pass
            return {"ok": True, "call_counts": dict(_CALL_COUNTS), "eager_call_counts": dict(_EAGER_CALL_COUNTS), "mem_allocated_gb": mem_gb}
        if action == "commit":
            _freeze_cached_methods(getattr(self, "model_runner", None))
            _freeze_ir_counters()
            _VLLM_ACTIVE_RESTORERS = []
            _VLLM_GRAPH_RECAPTURED_DIRTY = False
            return {"ok": True, "committed": True}
        if action != "ping":
            raise ValueError("Unsupported worker control action")

        pid = os.getpid()
        birth = pathlib.Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        pathlib.Path(root, f"hook_install_{pid}.json").write_text(json.dumps({
            "pid": pid, "starttime": birth, "target": "vllm_worker_extension", "patched": True,
            "ir_native_rebind": True, "aot_forward_rebind": True, "aot_profile_warmup": True,
            "aot_child_rebind": True}))
        parallel = self.parallel_config
        runner = self.model_runner
        cuda_device = None
        if str(self.device).startswith("cuda"):
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                prop = torch.cuda.get_device_properties(self.device)
                cuda_device = {"name": prop.name, "capability": [prop.major, prop.minor], "memory_bytes": prop.total_memory}
        module_types = {}
        model = getattr(runner, "model", None)
        if model is not None:
            modules = model.modules() if hasattr(model, "modules") else [model]
            for module in modules:
                cls = type(module); name = cls.__module__ + "." + cls.__qualname__
                if name in module_types:
                    continue
                try:
                    source = inspect.getsourcefile(cls)
                except (TypeError, OSError):
                    source = None
                module_types[name] = {"class": name, "source_file": source}
                if len(module_types) >= 128:
                    break
        graph_objects = {}
        for name, value in vars(runner).items():
            if "graph" in name and not name.startswith("__"):
                graph_objects[name] = {"type": type(value).__name__}
                if isinstance(value, (dict, list, tuple)):
                    graph_objects[name]["entries"] = len(value)
                elif isinstance(value, (str, int, bool, type(None))):
                    graph_objects[name]["value"] = value
        return {
            "ok": True, "run_dir": root, "generation": generation, "pid": pid, "starttime": birth,
            "rank": int(self.rank), "local_rank": int(self.local_rank),
            "dp_rank": int(getattr(parallel, "data_parallel_rank", 0)),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "data_parallel_size": int(parallel.data_parallel_size),
            "runner_class": type(runner).__module__ + "." + type(runner).__qualname__,
            "device": str(self.device), "graph_objects": graph_objects,
            "cuda_runtime_device": cuda_device,
            "loaded_module_types": list(module_types.values()),
            "graph_mode": str(self.compilation_config.cudagraph_mode),
            "compilation_mode": str(getattr(self.compilation_config, "mode", "")),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "max_num_seqs": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "capabilities": {"inspection": True, "hot_update": True, "graph_recapture": True},
        }
