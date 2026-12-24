"""Preflight Environment & One-Click Reproduction Diagnostics (`redrsi_serve/doctor.py`).

Provides both human-readable bilingual checklists (`./redrsi-serve doctor`) and a
machine-readable JSON contract (`./redrsi-serve doctor --json`) for AI coding agents
(Claude Code, Codex, Cursor, Antigravity, etc.) to verify readiness before running
live autonomous RSI optimization or 3-way scenario ablations.

Zero third-party pip dependencies (Python >= 3.9 standard library only).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.engine import _resolve_serving_python, detect_accelerator_profile
from redrsi_serve.scheduler_and_agents import _is_private_or_local_url, load_dotenv_if_present


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ACCELERATOR_LOCK_PATH = pathlib.Path("/tmp/redrsi-serve-accelerator.lock")

_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "EMPTY",
        "sk-your-api-key",
        "sk-replace-with-your-api-key",
        "YOUR_API_KEY",
    }
)
_ENGINE_PACKAGES = ("torch", "sglang", "vllm", "vllm_ascend")
_MIN_DISK_FREE_GB = 10.0


def _probe_python_packages(python_bin: str) -> Dict[str, bool]:
    """Check whether torch/sglang/vllm/vllm_ascend specs exist without importing CUDA."""
    code = (
        "import importlib.util, json; "
        f"mods = {list(_ENGINE_PACKAGES)!r}; "
        "print(json.dumps({m: (importlib.util.find_spec(m) is not None) for m in mods}))"
    )
    try:
        proc = subprocess.run(
            [python_bin, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return {mod: bool(data.get(mod, False)) for mod in _ENGINE_PACKAGES}
    except Exception:
        pass
    return {mod: False for mod in _ENGINE_PACKAGES}


def _detect_engine_state(
    pkgs: Dict[str, bool],
    accel_vendor: str,
    explicit_kind: str,
) -> Dict[str, Any]:
    detected: List[str] = []
    if pkgs.get("sglang"):
        detected.append("sglang")
    if pkgs.get("vllm_ascend"):
        detected.append("vllm-ascend")
    elif pkgs.get("vllm"):
        detected.append("vllm")

    if explicit_kind and explicit_kind != "auto":
        recommended = explicit_kind
    elif accel_vendor == "ppu":
        # Zhenwu PPU runs SGLang through a CUDA-compat layer (no vLLM/torch_npu).
        recommended = "sglang"
    elif accel_vendor == "kunlun":
        # Kunlunxin P800 runs SGLang (`sglang-kunlun` over `torch_xmlir` + `BKCL`).
        recommended = "sglang"
    elif accel_vendor == "ascend" or pkgs.get("vllm_ascend"):
        recommended = "vllm"
    elif pkgs.get("sglang"):
        recommended = "sglang"
    elif pkgs.get("vllm"):
        recommended = "vllm"
    else:
        recommended = ""

    ready = bool(recommended) and (
        (recommended == "sglang" and pkgs.get("sglang", False))
        or (recommended == "vllm" and (pkgs.get("vllm", False) or pkgs.get("vllm_ascend", False)))
        or recommended == "openai"
    )
    return {
        "packages": pkgs,
        "detected": detected,
        "recommended_engine_kind": recommended,
        "ready": ready,
    }


def _probe_api_reachability(api_base: str, api_key: str, is_local: bool) -> Tuple[bool, str]:
    probe_url = api_base if api_base.endswith("/models") else f"{api_base}/models"
    req = urllib.request.Request(probe_url, method="GET")
    if api_key and api_key != "EMPTY":
        req.add_header("Authorization", f"Bearer {api_key}")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if is_local
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=8) as resp:
            return 200 <= int(resp.status) < 400, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        # Some OpenAI-compatible gateways return 404/405 on GET /models while /chat/completions works.
        if exc.code in (404, 405):
            return True, f"HTTP {exc.code} (endpoint reachable; /models not exposed)"
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _probe_llm_api(
    env: Dict[str, str],
    env_files_found: List[str],
    check_api: bool = False,
) -> Dict[str, Any]:
    api_base = (
        env.get("REDRSI_LLM_API_BASE")
        or env.get("OPENAI_BASE_URL")
        or env.get("ORSI_LLM_API_BASE")
        or env.get("OPENAI_API_BASE")
        or ""
    ).strip().rstrip("/")
    api_key = (
        env.get("REDRSI_LLM_API_KEY")
        or env.get("OPENAI_API_KEY")
        or env.get("ORSI_LLM_API_KEY")
        or ""
    ).strip()
    model = (
        env.get("REDRSI_LLM_MODEL")
        or env.get("OPENAI_MODEL")
        or env.get("ORSI_LLM_MODEL")
        or env.get("OPEN_RSI_LLM_MODEL")
        or ""
    ).strip()

    is_local = _is_private_or_local_url(api_base) if api_base else False
    has_real_key = bool(api_key) and api_key not in _PLACEHOLDER_KEYS
    key_ok = has_real_key or is_local
    configured = bool(api_base) and bool(model) and key_ok

    missing = [
        name
        for name, present in (
            ("OPENAI_BASE_URL", bool(api_base)),
            ("OPENAI_API_KEY", key_ok),
            ("OPENAI_MODEL", bool(model)),
        )
        if not present
    ]

    reachable: Optional[bool] = None
    reachability_detail = ""
    if check_api and configured:
        reachable, reachability_detail = _probe_api_reachability(api_base, api_key, is_local)

    return {
        "configured": configured,
        "api_base": api_base,
        "model": model,
        "is_private_or_local": is_local,
        "api_key_set": has_real_key,
        "missing": missing,
        "reachable": reachable,
        "reachability_detail": reachability_detail,
        "env_files_found": env_files_found,
    }


def _inspect_model_path(model_path_str: str) -> Dict[str, Any]:
    raw = str(model_path_str or "").strip()
    if not raw:
        return {
            "provided": False,
            "path": "",
            "valid": False,
            "has_config_json": False,
            "model_type": "",
            "weight_files": 0,
            "detail": "Not provided (pass --model /path/to/local/model to validate)",
        }

    path = pathlib.Path(raw).expanduser().resolve()
    if not path.is_dir():
        return {
            "provided": True,
            "path": str(path),
            "valid": False,
            "has_config_json": False,
            "model_type": "",
            "weight_files": 0,
            "detail": f"Directory does not exist: {path}",
        }

    cfg_fp = path / "config.json"
    has_cfg = cfg_fp.is_file()
    model_type = ""
    if has_cfg:
        try:
            cfg = json.loads(cfg_fp.read_text(encoding="utf-8", errors="ignore"))
            model_type = str(cfg.get("model_type") or (cfg.get("architectures") or [""])[0] or "")
        except Exception:
            model_type = ""

    weight_files = sum(
        len(list(path.glob(pattern))) for pattern in ("*.safetensors", "*.bin", "*.pt")
    )
    return {
        "provided": True,
        "path": str(path),
        "valid": has_cfg,
        "has_config_json": has_cfg,
        "model_type": model_type,
        "weight_files": weight_files,
        "detail": "OK" if has_cfg else "Missing config.json in model directory",
    }


def _check_accelerator_lock(lock_path: pathlib.Path = ACCELERATOR_LOCK_PATH) -> Dict[str, Any]:
    if not lock_path.exists():
        return {"held": False, "path": str(lock_path)}
    try:
        with lock_path.open("a+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                return {"held": False, "path": str(lock_path)}
            except BlockingIOError:
                return {"held": True, "path": str(lock_path)}
    except OSError:
        return {"held": False, "path": str(lock_path)}


def _list_available_scenarios(repo_root: pathlib.Path = REPO_ROOT) -> List[str]:
    rel_dir = repo_root / "engines" / "releases"
    if not rel_dir.is_dir():
        return []
    return sorted(
        entry.name
        for entry in rel_dir.iterdir()
        if entry.is_dir() and (entry / "start_server.sh").is_file()
    )


def _compute_missing_requirements(
    *,
    py_ok: bool,
    has_accel: bool,
    has_engine: bool,
    llm_api: Dict[str, Any],
    model_info: Dict[str, Any],
    lock_held: bool,
) -> List[str]:
    missing: List[str] = []
    if not py_ok:
        missing.append("python>=3.9")
    if not has_accel:
        missing.append("gpu_or_npu_accelerator")
    if not has_engine:
        missing.append("serving_engine(sglang_or_vllm)")
    if not llm_api["configured"]:
        missing.extend(llm_api["missing"])
    elif llm_api["reachable"] is False:
        missing.append(f"llm_api_unreachable({llm_api['reachability_detail']})")
    if not model_info["provided"]:
        missing.append("model_path(--model)")
    elif not model_info["valid"]:
        missing.append(f"invalid_model_path({model_info['detail']})")
    if lock_held:
        missing.append("active_redrsi_lock(run ./redrsi-serve stop)")
    return missing


def _build_recommended_commands(
    model_info: Dict[str, Any],
    rec_engine_kind: str,
    accel_vendor: str,
) -> Dict[str, str]:
    model_arg = model_info["path"] if model_info["provided"] else "/path/to/your/local/model"
    eng_arg = rec_engine_kind or "sglang"
    sample_scenario = (
        "vllm-ascend-16xAscend910C-DS-V4.1"
        if accel_vendor == "ascend"
        else (
            "sglang-16xPPU-ZW810E-DS-V4.1"
            if accel_vendor == "ppu"
            else (
                "sglang-8xKunlunP800-Qwen-35B"
                if accel_vendor == "kunlun"
                else ("vllm-8xH800-Qwen-27B" if eng_arg == "vllm" else "sglang-8xH800-Qwen-27B")
            )
        )
    )
    prep_backend = (
        "vllm-ascend"
        if accel_vendor == "ascend"
        else ("ppu" if accel_vendor == "ppu" else ("kunlun" if accel_vendor == "kunlun" else eng_arg))
    )
    return {
        "preflight_tests": "PYTHONPATH=. python3 -m unittest discover -s tests",
        "zero_gpu_demo": "./redrsi-serve demo --once",
        "prepare_hotswap_engine": f"./redrsi-serve prepare-engine --backend {prep_backend}",
        "live_rsi_start": (
            f"./redrsi-serve start --model {model_arg} --engine-src auto "
            f"--engine-kind {eng_arg} --minimal-baseline --allow-cold-restart "
            f"--max-minutes 30 --daemon"
        ),
        "live_rsi_monitor": "./redrsi-serve tui --once",
        "live_rsi_stop": "./redrsi-serve stop",
        "ablation_3way": (
            f"python3 engines/run_3way_ablation.py --scenario {sample_scenario} "
            f"--model-path {model_arg} --output-json runs/ablation_result.json"
        ),
    }


def collect_doctor_report(
    *,
    model_path: str = "",
    engine_kind: str = "auto",
    python_bin: str = "",
    check_api: bool = False,
    repo_root: Optional[pathlib.Path] = None,
    cwd: Optional[pathlib.Path] = None,
    env: Optional[Dict[str, str]] = None,
    accelerator_profile: Optional[Dict[str, Any]] = None,
    installed_packages: Optional[Dict[str, bool]] = None,
    lock_path: pathlib.Path = ACCELERATOR_LOCK_PATH,
) -> Dict[str, Any]:
    """Assemble the full preflight readiness report for humans and AI coding agents."""
    root = (repo_root or REPO_ROOT).resolve()
    work_dir = (cwd or pathlib.Path.cwd()).resolve()

    if env is None:
        load_dotenv_if_present([work_dir, root])
        effective_env = dict(os.environ)
    else:
        effective_env = dict(env)

    resolved_py = _resolve_serving_python(python_bin)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 9)

    accel = (
        dict(accelerator_profile)
        if accelerator_profile is not None
        else detect_accelerator_profile(python_bin=resolved_py, environment=effective_env)
    )
    accel_vendor = str(accel.get("vendor", "generic"))
    has_accel = accel_vendor != "generic"

    pkgs = (
        dict(installed_packages)
        if installed_packages is not None
        else _probe_python_packages(resolved_py)
    )
    engine_state = _detect_engine_state(pkgs, accel_vendor, engine_kind)

    env_files_found = list(
        dict.fromkeys(
            str(path)
            for path in (pathlib.Path.home() / ".redrsi.env", root / ".redrsi.env", work_dir / ".redrsi.env")
            if path.is_file()
        )
    )
    llm_api = _probe_llm_api(effective_env, env_files_found, check_api=check_api)
    model_info = _inspect_model_path(model_path)
    lock_info = _check_accelerator_lock(lock_path)

    try:
        disk_free_gb = round(shutil.disk_usage(work_dir).free / (1024 ** 3), 1)
    except OSError:
        disk_free_gb = -1.0

    api_ok = bool(llm_api["configured"]) and llm_api["reachable"] is not False
    base_live_ok = (
        py_ok and has_accel and engine_state["ready"] and api_ok and not lock_info["held"]
    )
    ready_live_rsi = base_live_ok and bool(model_info["valid"])
    ready_ablation = py_ok and has_accel and engine_state["ready"] and not lock_info["held"]

    missing_for_live_rsi = _compute_missing_requirements(
        py_ok=py_ok,
        has_accel=has_accel,
        has_engine=engine_state["ready"],
        llm_api=llm_api,
        model_info=model_info,
        lock_held=lock_info["held"],
    )
    recommended_mode = (
        "live_rsi"
        if ready_live_rsi
        else ("ablation_3way" if ready_ablation else "0-gpu-demo")
    )

    return {
        "schema_version": "1.0",
        "repo_root": str(root),
        "python": {
            "control_python": sys.executable,
            "version": py_ver,
            "ok": py_ok,
            "serving_python": resolved_py,
        },
        "accelerator": {
            "has_accelerator": has_accel,
            "vendor": accel_vendor,
            "count": int(accel.get("count", 0)) if has_accel else 0,
            "name": accel.get("name", "None") if has_accel else "None (0-GPU host)",
            "mem_gb": accel.get("mem_gb", 0.0) if has_accel else 0.0,
            "arch": accel.get("arch", "none") if has_accel else "none",
        },
        "engines": engine_state,
        "llm_api": llm_api,
        "model": model_info,
        "disk": {
            "cwd": str(work_dir),
            "free_gb": disk_free_gb,
            "ok": disk_free_gb < 0 or disk_free_gb >= _MIN_DISK_FREE_GB,
        },
        "accelerator_lock": lock_info,
        "available_scenarios": _list_available_scenarios(root),
        "ready_for": {
            "zero_gpu_demo": py_ok,
            "live_rsi": ready_live_rsi,
            "live_rsi_needs_model_path": base_live_ok and not model_info["provided"],
            "ablation_3way": ready_ablation,
        },
        "recommended_mode": recommended_mode,
        "missing_for_live_rsi": missing_for_live_rsi,
        "recommended_commands": _build_recommended_commands(
            model_info, engine_state["recommended_engine_kind"], accel_vendor
        ),
    }


def format_doctor_report(report: Dict[str, Any], lang: str = "en") -> str:
    """Format a doctor JSON report as a concise English or Chinese terminal checklist."""
    zh = lang == "zh"
    ok_tag, warn_tag, miss_tag = "[OK]  ", "[WARN]", "[MISS]"

    title = (
        "RedRSI-Serve 环境自检与一键启动指引 (doctor)"
        if zh
        else "RedRSI-Serve Preflight Doctor"
    )
    lines = [f"=== {title} ==="]

    py = report["python"]
    lines.append(
        f"  {ok_tag if py['ok'] else miss_tag} Python      : {py['version']} (serving: {py['serving_python']})"
    )

    acc = report["accelerator"]
    if acc["has_accelerator"]:
        mem = f", {acc['mem_gb']} GB" if acc.get("mem_gb") else ""
        lines.append(
            f"  {ok_tag} Accelerator : {acc['count']}x {acc['name']} ({acc['vendor']}/{acc['arch']}{mem})"
        )
    else:
        msg = (
            "未检测到 GPU/NPU（可运行 0-GPU Demo 与单元测试）"
            if zh
            else "No GPU/NPU detected (0-GPU demo & unit tests available)"
        )
        lines.append(f"  {warn_tag} Accelerator : {msg}")

    eng = report["engines"]
    if eng["ready"]:
        lines.append(
            f"  {ok_tag} Engine      : {', '.join(eng['detected'])} (--engine-kind {eng['recommended_engine_kind']})"
        )
    else:
        msg = (
            "未在当前 Python 环境中检测到 sglang / vllm / vllm-ascend"
            if zh
            else "Neither sglang nor vllm/vllm-ascend found in serving Python"
        )
        lines.append(f"  {warn_tag} Engine      : {msg}")

    api = report["llm_api"]
    if api["configured"]:
        reach = f" | probe={api['reachability_detail']}" if api["reachable"] is not None else ""
        tag = miss_tag if api["reachable"] is False else ok_tag
        lines.append(f"  {tag} LLM API     : model={api['model']} @ {api['api_base']}{reach}")
    else:
        miss = ", ".join(api["missing"])
        hint = (
            f"未配置 ({miss}) — 请先 cp .redrsi.env.example .redrsi.env 并填写"
            if zh
            else f"Not configured ({miss}) — copy .redrsi.env.example to .redrsi.env"
        )
        lines.append(f"  {miss_tag} LLM API     : {hint}")

    mod = report["model"]
    if mod["provided"]:
        if mod["valid"]:
            mtype = f" ({mod['model_type']})" if mod["model_type"] else ""
            lines.append(f"  {ok_tag} Model       : {mod['path']}{mtype}, weights={mod['weight_files']}")
        else:
            lines.append(f"  {miss_tag} Model       : {mod['detail']}")
    else:
        hint = (
            "未传入 --model（启动优化时需指定本地模型目录）"
            if zh
            else "Not specified (pass --model /path/to/model when starting)"
        )
        lines.append(f"  {warn_tag} Model       : {hint}")

    disk = report["disk"]
    if disk["free_gb"] >= 0:
        lines.append(
            f"  {ok_tag if disk['ok'] else warn_tag} Disk Free   : {disk['free_gb']} GB ({disk['cwd']})"
        )

    if report["accelerator_lock"]["held"]:
        msg = (
            "检测到已有 RedRSI-Serve 正在占用加速器，请先执行 ./redrsi-serve stop"
            if zh
            else "Active accelerator lock held — run ./redrsi-serve stop first"
        )
        lines.append(f"  {miss_tag} Lock        : {msg}")

    cmds = report["recommended_commands"]
    lines.append("")
    lines.append("推荐下一步命令:" if zh else "Recommended Next Commands:")
    lines.append(f"  1) {'运行 0-GPU 单元测试' if zh else 'Run 0-GPU unit tests'}:")
    lines.append(f"     {cmds['preflight_tests']}")
    if acc["has_accelerator"]:
        lines.append(
            f"  2) {'启动 30 分钟自主优化 (Live RSI)' if zh else 'Start 30-min Live Autonomous RSI'}:"
        )
        lines.append(f"     {cmds['live_rsi_start']}")
        lines.append(f"  3) {'查看实时进度 / 停止' if zh else 'Inspect progress / stop'}:")
        lines.append(f"     {cmds['live_rsi_monitor']}   |   {cmds['live_rsi_stop']}")
    else:
        lines.append(f"  2) {'无卡交互体验 (TUI / Web 演示)' if zh else 'Run 0-GPU interactive demo'}:")
        lines.append(f"     {cmds['zero_gpu_demo']}")

    if report["missing_for_live_rsi"]:
        hdr = "启动真实集群 RSI 前还需补齐:" if zh else "Still needed for Live GPU/NPU RSI:"
        lines.append("")
        lines.append(f"{hdr} {', '.join(report['missing_for_live_rsi'])}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="redrsi-serve doctor",
        description="Preflight environment check and AI-agent readiness probe",
    )
    parser.add_argument("--model", default="", help="Optional local model directory path to validate")
    parser.add_argument(
        "--engine-kind",
        default="auto",
        choices=["auto", "sglang", "vllm", "openai"],
        help="Target serving engine kind",
    )
    parser.add_argument("--python-bin", default="", help="Optional serving Python interpreter path")
    parser.add_argument(
        "--check-api",
        action="store_true",
        help="Actively probe configured LLM API endpoint reachability",
    )
    parser.add_argument("--lang", choices=["en", "zh"], default="en", help="Human output language: 'en' or 'zh'")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON (for scripts & AI agents)")
    args = parser.parse_args(argv)

    report = collect_doctor_report(
        model_path=args.model,
        engine_kind=args.engine_kind,
        python_bin=args.python_bin,
        check_api=args.check_api,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    else:
        print(format_doctor_report(report, lang=args.lang), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
