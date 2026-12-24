"""Small resident operator comparisons; never a substitute for the model gate.

Inputs are explicitly declared by the investigator and recorded with the result.
Only graph replay is timed. Trusted candidate code has the same trust boundary
as an engine patch; this module is not a security sandbox.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import importlib
import json
import math
import os
import pathlib
import statistics
import sys
import time
import types
from typing import Any, Callable, Dict, List, Optional, Tuple


_ALLOWED_PREFIXES = (
    "torch",
    "torch_npu",
    "triton",
    "sglang.kernels",
    "sglang.srt.layers",
    "sgl_kernel",
    "flashinfer",
    "vllm_ascend.ops",
    "vllm.model_executor.layers",
    "aiter",
    "hpc",
)
_DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int32": 4,
    "int64": 8,
    "bool": 1,
}
_MAX_SOURCE_CHARS = 40000
_MAX_INPUT_BYTES = 512 * 1024 * 1024
_FATAL_ERROR_TOKENS = (
    "device-side assert",
    "illegal memory",
    "cuda error",
    "capture",
    "acl error",
    "npu error",
)


def _matches_allowed_namespace(name: str) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in _ALLOWED_PREFIXES)


def queued_probe_callback(
    scheduler: Any,
    board: Any,
    agent_id: str,
    role: str,
    snapshot: Dict[str, Any],
    stop_ev: Any,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Identical probe capability and cancellation semantics for every search arm."""

    def run(spec: Dict[str, Any]) -> Dict[str, Any]:
        if stop_ev.is_set() or board.should_stop()[0]:
            return {"ok": False, "error": "Controller stopping"}
        if spec.get("probe_kind") != "operator_compare":
            return {
                "ok": True,
                "source": "last accepted runtime profile",
                "stage_waterfall": snapshot.get("stage_waterfall"),
                "hotspots": snapshot.get("hotspots"),
            }
        future = scheduler.submit_probe(agent_id, role, spec)
        while True:
            try:
                return future.result(timeout=2)
            except concurrent.futures.TimeoutError:
                if stop_ev.is_set() or board.should_stop()[0]:
                    # Running work must finish before its resident buffers can
                    # be released; cancellation is only safe while queued.
                    if future.cancel():
                        return {"ok": False, "error": "Queued probe cancelled on stop"}

    return run


def validate_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Validate operator-probe namespaces, candidate AST, and bounded tensor inputs."""
    module_name = str(spec.get("reference_module", ""))
    symbol_name = str(spec.get("reference_symbol", ""))
    if (
        not _matches_allowed_namespace(module_name)
        or not symbol_name
        or "__" in symbol_name
        or "__" in module_name
    ):
        raise ValueError(
            "Reference must be in an operator namespace: " + ", ".join(_ALLOWED_PREFIXES)
        )

    source = str(spec.get("candidate_source", ""))
    if not source or len(source) > _MAX_SOURCE_CHARS:
        raise ValueError("Supply a bounded candidate function source")

    tree = ast.parse(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name == "candidate" for node in tree.body):
        raise ValueError("Candidate source must define candidate")

    allowed_top_nodes = (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)
    for node in tree.body:
        if not isinstance(node, allowed_top_nodes):
            raise ValueError(
                "Only function definitions, imports and literal constants are allowed at module scope"
            )
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            ast.literal_eval(node.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError("Relative imports are not supported")
            imported = [node.module or ""]
        else:
            continue
        if any(not _matches_allowed_namespace(name) for name in imported):
            raise ValueError("Probe imports are limited to tensor/kernel libraries")

    total_bytes = 0
    tensor_count = 0
    all_args = list(spec.get("arguments") or []) + list(
        (spec.get("keyword_arguments") or {}).values()
    )
    for argument in all_args:
        if not isinstance(argument, dict) or set(argument) not in ({"tensor"}, {"value"}):
            raise ValueError("Arguments use either tensor specifications or literal values")
        if "tensor" not in argument:
            continue
        tensor = argument["tensor"]
        dtype = tensor.get("dtype", "float16")
        shape = tensor.get("shape")
        if (
            dtype not in _DTYPE_BYTES
            or not isinstance(shape, list)
            or len(shape) > 8
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise ValueError("Invalid tensor shape/dtype")
        total_bytes += math.prod(shape) * _DTYPE_BYTES[dtype]
        tensor_count += 1

    if not tensor_count or total_bytes > _MAX_INPUT_BYTES:
        raise ValueError("Probe needs tensor inputs totaling at most 512 MiB")

    spec_digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return {"input_bytes": total_bytes, "spec_sha256": spec_digest}


def _resolve_reference_callable(reference_module: str, reference_symbol: str) -> Callable[..., Any]:
    components = reference_module.split(".")
    reference: Any = None
    for end in range(len(components), 0, -1):
        try:
            reference = importlib.import_module(".".join(components[:end]))
            for component in components[end:]:
                reference = getattr(reference, component)
            break
        except ModuleNotFoundError as exc:
            if not reference_module.startswith(exc.name or ""):
                raise
    for component in reference_symbol.split("."):
        reference = getattr(reference, component)
    if not callable(reference):
        raise ValueError("Reference symbol is not callable")
    return reference


def _load_candidate_callable(
    spec: Dict[str, Any],
    artifact_dir: object,
    torch_mod: Any,
    reference: Callable[..., Any],
) -> Callable[..., Any]:
    directory = pathlib.Path(str(artifact_dir))
    directory.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(
        (spec["reference_module"] + spec["reference_symbol"] + spec["candidate_source"]).encode()
    ).hexdigest()
    mod_name = f"orsi_probe_{code_hash}"
    path = directory / f"{mod_name}.py"
    if not path.exists():
        tmp = directory / f"{mod_name}.{os.getpid()}.tmp"
        tmp.write_text(spec["candidate_source"])
        tmp.replace(path)

    module = types.ModuleType(mod_name)
    module.__file__ = str(path)
    module.__dict__.update(torch=torch_mod, math=math, reference=reference)
    sys.modules[mod_name] = module
    exec(compile(spec["candidate_source"], str(path), "exec"), module.__dict__)
    return module.candidate


def _materialize_inputs(
    spec: Dict[str, Any],
    torch_mod: Any,
    device: Any,
    generator: Any,
) -> Tuple[List[Any], Dict[str, Any]]:
    def materialize_one(argument: Dict[str, Any]) -> Any:
        if "value" in argument:
            return argument["value"]
        desc = argument["tensor"]
        dtype = getattr(torch_mod, desc.get("dtype", "float16"))
        shape = desc["shape"]
        distribution = desc.get("distribution", "normal")
        if distribution == "ones":
            tensor = torch_mod.ones(shape, dtype=dtype)
        elif dtype in (torch_mod.int32, torch_mod.int64, torch_mod.bool):
            tensor = torch_mod.randint(
                int(desc.get("low", 0)),
                int(desc.get("high", 2)),
                shape,
                generator=generator,
            ).to(dtype)
        else:
            tensor = torch_mod.randn(shape, generator=generator).to(dtype)
        return tensor.to(device)

    pos_args = [materialize_one(item) for item in spec.get("arguments", [])]
    kw_args = {
        key: materialize_one(val) for key, val in (spec.get("keyword_arguments") or {}).items()
    }
    return pos_args, kw_args


def _compare_pytrees(expected: Any, actual: Any, torch_mod: Any) -> Tuple[bool, Optional[float]]:
    from torch.utils._pytree import tree_flatten

    lhs, lhs_struct = tree_flatten(expected)
    rhs, rhs_struct = tree_flatten(actual)
    passed = lhs_struct == rhs_struct
    max_abs: Optional[float] = 0.0
    if not passed:
        return False, max_abs

    for exp_item, act_item in zip(lhs, rhs):
        if isinstance(exp_item, torch_mod.Tensor):
            if (
                not isinstance(act_item, torch_mod.Tensor)
                or exp_item.shape != act_item.shape
                or exp_item.dtype != act_item.dtype
            ):
                return False, max_abs
            if exp_item.device != act_item.device:
                exp_item = exp_item.to(act_item.device)
            if exp_item.is_floating_point():
                tol = (
                    0.02
                    if exp_item.dtype == torch_mod.bfloat16
                    else (0.002 if exp_item.dtype == torch_mod.float16 else 1e-5)
                )
                finite = bool(torch_mod.isfinite(exp_item).all() and torch_mod.isfinite(act_item).all())
                passed = passed and finite and bool(
                    torch_mod.allclose(exp_item, act_item, rtol=tol, atol=tol)
                )
                if finite and max_abs is not None:
                    diff = float((exp_item - act_item).abs().max().item())
                    max_abs = max(max_abs, diff)
                elif not finite:
                    max_abs = None
            else:
                passed = passed and bool(torch_mod.equal(exp_item, act_item))
        else:
            passed = passed and exp_item == act_item
    return bool(passed), max_abs


def _reset_tensors(dst_flat: List[Any], src_flat: List[Any], torch_mod: Any, mutated: bool) -> None:
    if not mutated:
        return
    for dst, src in zip(dst_flat, src_flat):
        if isinstance(dst, torch_mod.Tensor):
            dst.copy_(src)


def run_operator_probe(spec: Dict[str, Any], device: Any, artifact_dir: object) -> Dict[str, Any]:
    """Verify eager + two-seed graph-replay equivalence, then benchmark graph replay speed."""
    started = time.monotonic()
    identity = validate_spec(spec)

    import torch
    from torch.utils._pytree import tree_flatten, tree_map

    device = torch.device(device)
    # PPU-ZW810E is exposed through a CUDA-compatible torch.cuda fork, so it
    # arrives here as device.type == "cuda" and uses torch.cuda.CUDAGraph.  Do NOT
    # add "xpu" here: on PPU nodes torch.xpu exists but has zero devices, so an
    # xpu probe would be invalid (see skills/ppu-810e/SKILL.md).
    if device.type not in ("cuda", "npu"):
        raise ValueError("Operator probes require a real graph-capable accelerator")
    backend = getattr(torch, device.type)
    graph_class = getattr(backend, "CUDAGraph" if device.type == "cuda" else "NPUGraph", None)
    if graph_class is None or not hasattr(backend, "graph"):
        raise RuntimeError("Native graph API unavailable; eager results are not a substitute")
    if hasattr(backend, "mem_get_info"):
        free_mem, _ = backend.mem_get_info()
        if free_mem < 16 * identity["input_bytes"] + 256 * 1024 * 1024:
            raise ValueError(
                "Insufficient free memory for isolated probe copies and private graph pools"
            )

    reference = _resolve_reference_callable(spec["reference_module"], spec["reference_symbol"])
    candidate = _load_candidate_callable(spec, artifact_dir, torch, reference)
    seed = int(spec.get("seed", 0))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    base = _materialize_inputs(spec, torch, device, generator)

    def clone_tree(value: Any) -> Any:
        return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, value)

    ref_in = clone_tree(base)
    cand_in = clone_tree(base)

    with torch.inference_mode():
        expected = clone_tree((reference(*ref_in[0], **ref_in[1]), ref_in))
        actual = clone_tree((candidate(*cand_in[0], **cand_in[1]), cand_in))
        passed, max_abs = _compare_pytrees(expected, actual, torch)
        result: Dict[str, Any] = {
            "ok": True,
            "accuracy_passed": bool(passed),
            "max_abs_error": max_abs,
            **identity,
            "scope": "operator-only declared-input diagnostic; no model acceptance or end-task quality claim",
            "input_origin": spec.get("input_origin", "caller-declared, not runtime-captured"),
            "device": str(device),
            "worker_pid": os.getpid(),
            "graph_replay": False,
        }
        if not passed:
            result["wall_sec"] = round(time.monotonic() - started, 4)
            return result

        initial_tensors, _ = tree_flatten(base)
        mutated = any(
            isinstance(x, torch.Tensor) and not torch.equal(x, y)
            for altered in (ref_in, cand_in)
            for x, y in zip(initial_tensors, tree_flatten(altered)[0])
        )
        expected_cpu = tree_map(
            lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x, expected
        )
        del expected, actual, ref_in, cand_in

        calls = max(1, min(32, int(spec.get("graph_calls_per_replay", 16))))
        replays = max(1, min(32, int(spec.get("replays", 16))))
        repeats = max(3, min(7, int(spec.get("repeats", 5))))

        stream = backend.Stream()
        backend.synchronize()
        graphs: Dict[str, Any] = {}
        outputs: Dict[str, Any] = {}
        bindings: Dict[str, Any] = {}
        warm_us: List[float] = []

        for label, fn in (("reference", reference), ("candidate", candidate)):
            static = clone_tree(base)
            flat_static, _ = tree_flatten(static)
            bindings[label] = static  # Graph inputs allocated outside capture must stay alive.
            with backend.stream(stream):
                for _ in range(3):
                    _reset_tensors(flat_static, initial_tensors, torch, mutated)
                    outputs[label] = fn(*static[0], **static[1])
                begin = backend.Event(enable_timing=True)
                end = backend.Event(enable_timing=True)
                _reset_tensors(flat_static, initial_tensors, torch, mutated)
                begin.record()
                outputs[label] = fn(*static[0], **static[1])
                end.record()
            end.synchronize()
            warm_us.append(max(0.1, begin.elapsed_time(end) * 1000.0))

        calls = min(calls, max(1, int(1000 / max(warm_us))))
        replays = min(replays, max(1, int(2000 / (calls * max(warm_us)))))

        for label, fn in (("reference", reference), ("candidate", candidate)):
            static = bindings[label]
            flat_static, _ = tree_flatten(static)
            backend.synchronize()
            graph = graph_class()
            with backend.graph(graph, stream=stream):
                for _ in range(calls):
                    _reset_tensors(flat_static, initial_tensors, torch, mutated)
                    outputs[label] = fn(*static[0], **static[1])
            graphs[label] = graph

        warmup_until = time.monotonic() + 0.05
        while time.monotonic() < warmup_until:
            for graph in graphs.values():
                graph.replay()
            backend.synchronize()

        graph_checks = {
            label: _compare_pytrees(expected_cpu, (outputs[label], bindings[label]), torch)
            for label in graphs
        }

        # Change the inputs and compare another replay with an eager oracle.
        # A graph captured on the wrong device/stream can otherwise appear to
        # pass by leaving the original eager outputs untouched.
        generator.manual_seed(seed + 1)
        fresh = _materialize_inputs(spec, torch, device, generator)
        for dst, value in zip(initial_tensors, tree_flatten(fresh)[0]):
            if isinstance(dst, torch.Tensor):
                dst.copy_(value)
        for static in bindings.values():
            for dst, value in zip(tree_flatten(static)[0], initial_tensors):
                if isinstance(dst, torch.Tensor):
                    dst.copy_(value)

        second = clone_tree(base)
        second_expected = clone_tree((reference(*second[0], **second[1]), second))
        backend.synchronize()
        for graph in graphs.values():
            graph.replay()
        backend.synchronize()

        second_checks = {
            label: _compare_pytrees(second_expected, (outputs[label], bindings[label]), torch)
            for label in graphs
        }
        all_graph_ok = all(item[0] for item in graph_checks.values()) and all(
            item[0] for item in second_checks.values()
        )
        result.update(
            eager_accuracy_passed=True,
            graph_accuracy_passed=all_graph_ok,
            graph_max_abs_error={label: val[1] for label, val in graph_checks.items()},
            second_input_graph_checks={
                label: {"passed": val[0], "max_abs_error": val[1]}
                for label, val in second_checks.items()
            },
            validated_seeds=[seed, seed + 1],
            timing_seed=seed + 1,
            graph_replay=True,
        )
        del fresh, second, second_expected

        if not all_graph_ok:
            result.update(accuracy_passed=False, wall_sec=round(time.monotonic() - started, 4))
            return result

        samples: Dict[str, List[float]] = {"reference": [], "candidate": []}
        for repeat in range(repeats):
            order = ("reference", "candidate") if repeat % 2 == 0 else ("candidate", "reference")
            for label in order:
                begin = backend.Event(enable_timing=True)
                end = backend.Event(enable_timing=True)
                with backend.stream(stream):
                    begin.record()
                    for _ in range(replays):
                        graphs[label].replay()
                    end.record()
                end.synchronize()
                samples[label].append(begin.elapsed_time(end) * 1000.0 / (calls * replays))

        medians = {label: statistics.median(vals) for label, vals in samples.items()}
        result.update(
            graph_replay=True,
            graph_calls_per_replay=calls,
            replays=replays,
            input_reset_included=mutated,
            latency_us_samples=samples,
            latency_us_median=medians,
            speedup=medians["reference"] / medians["candidate"],
            wall_sec=round(time.monotonic() - started, 4),
        )
        return result


def execute_operator_probe(spec: Dict[str, Any], device: Any, artifact_dir: object) -> Dict[str, Any]:
    """Run `run_operator_probe` under target device context and classify fatal hardware errors."""
    try:
        import torch

        target = torch.device(device)
        backend = getattr(torch, target.type)
        with backend.device(target):
            return run_operator_probe(spec, target, artifact_dir)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        fatal = any(token in error.lower() for token in _FATAL_ERROR_TOKENS)
        return {
            "ok": False,
            "error": error,
            "recovery_required": fatal,
            "worker_pid": os.getpid(),
            "scope": "failed operator diagnostic; no model acceptance",
        }
