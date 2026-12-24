"""Accelerator Discovery, Serving Python Resolution, and HTTP/Network Utilities."""

from __future__ import annotations

import contextlib
import glob
import importlib.util
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
)


def _resolve_engine_hook(name: str, default: Callable[..., Any]) -> Callable[..., Any]:
    """Honor `unittest.mock.patch('redrsi_serve.engine.<name>')` across runtime mixins."""
    facade = sys.modules.get("redrsi_serve.engine")
    if facade is not None and hasattr(facade, name):
        return getattr(facade, name)
    return default


from redrsi_serve.source_control import clone_independent
from redrsi_serve.workload_observation import observe_sglang_workers

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_ADMIN_KEY = "orsi-v12-admin"
_CUDA_COMPAT_CACHE: Dict[Tuple[str, str, str, str], bool] = {}
_CUDA_COMPAT_LOCK = threading.Lock()


def _cuda_compat_needed(
    python_bin: str,
    library_path: str,
    visible_devices: str,
    compat_dir: str,
) -> bool:
    key = (python_bin, library_path, visible_devices, compat_dir)
    with _CUDA_COMPAT_LOCK:
        if key not in _CUDA_COMPAT_CACHE:
            environment = os.environ.copy()
            environment["LD_LIBRARY_PATH"] = library_path
            environment["CUDA_VISIBLE_DEVICES"] = visible_devices
            if visible_devices == "__unset__":
                environment.pop("CUDA_VISIBLE_DEVICES", None)
            result = subprocess.run(
                [
                    python_bin,
                    "-c",
                    "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
                ],
                capture_output=True,
                env=environment,
                timeout=15,
                check=False,
            )
            _CUDA_COMPAT_CACHE[key] = result.returncode != 0
        return _CUDA_COMPAT_CACHE[key]

# Pure scheduler parameters updated in <0.1s without graph recapture (Tier-0 `hot_fast`)
HOT_SCHED_KEYS = SGLANG_TIER0_HOT_FAST_KEYS

# Runtime / CUDA-graph envelope keys updated in ~4s via in-memory Graph recapture (Tier-1 `hot_graph`, 0s weight reload!)
HOT_GRAPH_SCHED_KEYS = SGLANG_TIER1_HOT_GRAPH_KEYS

# Flags specific to only Prefill or only Decode when splitting `launch_cfg` in 1P1D mode
_PREFILL_ONLY_KEYS = frozenset({
    "chunked_prefill_size",
    "max_prefill_tokens",
    "prefill_attention_backend",
    "cuda_graph_backend_prefill",
    "disable_prefill_cuda_graph",
    "linear_attn_prefill_backend",
})
_DECODE_ONLY_KEYS = frozenset({
    "cuda_graph_max_bs_decode",
    "cuda_graph_bs",
    "decode_attention_backend",
    "disaggregation_decode_extra_slots",
    "linear_attn_decode_backend",
})


def _http_json_url(url: str, data: Any = None, timeout: float = 60.0, admin: bool = False, extra_headers=None) -> Any:
    body = None if data is None else json.dumps(data).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if admin:
        headers["Authorization"] = f"Bearer {_ADMIN_KEY}"
    headers.update(extra_headers or {})
    req = urllib.request.Request(url, data=body, headers=headers)
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read()
        try:
            return json.loads(raw)
        except Exception:
            return raw.decode("utf-8", errors="replace")


def _http_json(port: int, path: str, data: Any = None, timeout: float = 60.0, admin: bool = False, host: str = "127.0.0.1") -> Any:
    return _http_json_url(f"http://{host}:{port}{path}", data=data, timeout=timeout, admin=admin)


def _find_cuda_compat() -> Optional[str]:
    for p in sorted(glob.glob("/usr/local/cuda*/compat"), reverse=True):
        if pathlib.Path(p).is_dir() and list(pathlib.Path(p).glob("libcuda.so*")):
            return p
    return None


def _detect_local_ip() -> str:
    if os.environ.get("POD_IP"):
        return os.environ["POD_IP"].strip()
    with contextlib.suppress(Exception):
        raw = pathlib.Path("/proc/1/environ").read_bytes().decode("utf-8", errors="ignore")
        for kv in raw.split("\0"):
            if kv.startswith("POD_IP="):
                return kv.split("=", 1)[1].strip()
    with contextlib.suppress(Exception):
        out = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
        for tok in out.split():
            if tok.startswith(("10.", "172.", "192.168.")):
                return tok
    return "127.0.0.1"


def _detect_rdma_ib_devices() -> str:
    for env_k in ("REDRSI_IB_DEVICES", "ORSI_IB_DEVICES", "MOONCAKE_IB_DEVICE"):
        if os.environ.get(env_k):
            return os.environ[env_k].strip()
    with contextlib.suppress(Exception):
        raw = pathlib.Path("/proc/1/environ").read_bytes().decode("utf-8", errors="ignore")
        for kv in raw.split("\0"):
            if kv.startswith(("REDRSI_IB_DEVICES=", "MOONCAKE_IB_DEVICE=")):
                return kv.split("=", 1)[1].strip()
    with contextlib.suppress(Exception):
        out = subprocess.check_output(["ibstat", "-l"], text=True, timeout=4)
        devs = [ln.strip() for ln in out.splitlines() if ln.strip()]
        gdr = [d for d in devs if "gdr" in d]
        picked = gdr or devs
        if picked:
            return ",".join(picked)
    return "auto"


def _resolve_serving_python(python_bin: str = "") -> str:
    """Resolve the active serving Python interpreter without clobbering `sys.executable` when `python_bin` is empty."""
    raw = str(python_bin or "").strip()
    if raw:
        p = pathlib.Path(raw)
        if p.is_file():
            return str(p)
        w = shutil.which(raw)
        if w and pathlib.Path(w).is_file():
            return w

    if sys.executable and pathlib.Path(sys.executable).is_file():
        if any(importlib.util.find_spec(m) is not None for m in ("sglang", "vllm", "vllm_ascend", "torch")):
            return sys.executable

    candidates: List[str] = [
        "/opt/sglang/bin/python",
        "/opt/sglang/bin/python3",
        "/opt/vllm/bin/python",
        "/opt/vllm/bin/python3",
        *sorted(glob.glob("/usr/local/python3.*/bin/python3"), reverse=True),
    ]
    for cand in candidates:
        cp = pathlib.Path(cand)
        if not cp.is_file():
            continue
        root = cp.resolve().parents[1]
        if any(root.glob("lib/python*/site-packages/sglang")) or any(root.glob("lib/python*/site-packages/vllm")) or any(root.glob("lib/python*/site-packages/torch")):
            return str(cp)

    return sys.executable or shutil.which("python3") or "python3"


def detect_accelerator_profile(python_bin: str = sys.executable, environment=None) -> Dict[str, Any]:
    """Auto-detect NVIDIA CUDA, Huawei Ascend NPU, Kunlunxin XPU (`P800`), Alibaba Pingtouge PPU (`PPU-ZW810E`), or AMD ROCm."""
    environment=dict(environment or os.environ)
    # --- Baidu Kunlunxin XPU (`P800` / `P800 OAM`) -------------------------
    # Managed by `xpu-smi` (must run with cleared LD_LIBRARY_PATH so container CUDA 13
    # paths do not clash with Kunlun `xcudart` shim) and `XPU_VISIBLE_DEVICES` / `BKCL_*`.
    xpu_smi_bin = shutil.which("xpu-smi", path=environment.get("PATH")) or (
        "/usr/local/xpu/bin/xpu-smi" if pathlib.Path("/usr/local/xpu/bin/xpu-smi").is_file() else None
    )
    kunlun_env = any(
        key in environment
        for key in ("XPU_VISIBLE_DEVICES", "CXPU_VISIBLE_DEVICES", "XMLIR_HOME", "BKCL_RING_BUFFER_SIZE")
    ) or pathlib.Path("/dev/xpuctrl").exists()
    if xpu_smi_bin or kunlun_env:
        try:
            count = 0
            mem_gb = 96.0  # Kunlunxin P800 OAM ships 96 GiB HBM per card.
            raw_chip = "P800 OAM"
            detected_kunlun = bool(kunlun_env)
            if xpu_smi_bin:
                clean_xpu_env = {**environment, "LD_LIBRARY_PATH": ""}
                xr = subprocess.run([xpu_smi_bin], capture_output=True, text=True, timeout=5, check=False, env=clean_xpu_env)
                xout = xr.stdout or ""
                if xr.returncode == 0 and ("XPU-SMI" in xout or "P800" in xout or "Kunlun" in xout):
                    detected_kunlun = True
                    mem_rows = re.findall(r"\|\s*(\d+)\s*MiB\s*/\s*(\d+)\s*MiB\s*\|\s*(\d+)%", xout)
                    name_rows = re.findall(r"\|\s*\d+\s+([A-Za-z0-9_-]+(?:\s+OAM|\s+PCIe)?)\s+", xout)
                    count = len(mem_rows) or len(name_rows) or 0
                    if mem_rows and float(mem_rows[0][1]) > 0:
                        raw_mem = float(mem_rows[0][1])
                        mem_gb = round(raw_mem / 1024.0, 1) if raw_mem > 1024.0 else round(raw_mem, 1)
                    if name_rows:
                        raw_chip = name_rows[0].strip()
            if detected_kunlun:
                vis = (
                    environment.get("XPU_VISIBLE_DEVICES", "").strip()
                    or environment.get("CXPU_VISIBLE_DEVICES", "").strip()
                )
                vis_cnt = len([x for x in vis.split(",") if x.strip()]) if vis else 0
                count = vis_cnt or count or 8
                chip = raw_chip if "kunlun" in raw_chip.lower() else f"Kunlunxin {raw_chip}"
                return {
                    "vendor": "kunlun",
                    "count": max(1, count),
                    "mem_gb": mem_gb,
                    "name": chip,
                    "arch": "kl3_xpu",
                    "visible_env": "XPU_VISIBLE_DEVICES",
                    "native_ext_backend": "triton_xpu",
                }
        except Exception:
            pass

    # --- Alibaba Pingtouge Zhenwu PPU (PPU-ZW810E) -------------------------
    # Runs SGLang through a CUDA-compat torch.cuda layer; NOT torch.xpu, NOT vLLM,
    # NOT nvidia-smi.  See skills/ppu-810e/SKILL.md for the full platform model.
    ppu_tool = shutil.which("ppu-smi", path=environment.get("PATH"))
    ppu_env = any(
        key in environment
        for key in ("PPU_SDK", "PPU_HOME", "PPU_VERSION", "PPU_VISIBLE_DEVICES", "PPU_DRIVER_PATH")
    )
    if ppu_tool or ppu_env:
        try:
            count = 0
            name = "PPU-ZW810E"
            raw_inventory = ""
            if ppu_tool:
                pr = subprocess.run(["ppu-smi", "-L"], capture_output=True, text=True,
                                    timeout=6, check=False, env=environment)
                raw_inventory = pr.stdout or ""
                inventory_lines = [ln for ln in raw_inventory.splitlines()
                                   if "PPU" in ln and ":" in ln]
                count = len(inventory_lines)
                nm = re.search(r"PPU-ZW\d+[A-Z]*|PPU-[A-Za-z0-9_-]+", raw_inventory)
                if nm:
                    name = nm.group(0).strip(" ,:")
            vis = (
                environment.get("CUDA_VISIBLE_DEVICES", "").strip()
                or environment.get("PPU_VISIBLE_DEVICES", "").strip()
            )
            vis_cnt = len([x for x in vis.split(",") if x.strip()]) if vis else 0
            count = vis_cnt or count or 16
            mem_gb = 96.0  # ZW810E ships 96 GiB HBM per card.
            try:
                if ppu_tool:
                    mr = subprocess.run(
                        ["ppu-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=6, check=False, env=environment,
                    )
                    first_lines = (mr.stdout or "").strip().splitlines()
                    if first_lines:
                        raw_val = float(first_lines[0].strip().split(",")[0].strip())
                        if raw_val > 0:
                            mem_gb = round(raw_val / 1024.0, 1) if raw_val > 1024.0 else round(raw_val, 1)
            except Exception:
                pass
            arch = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "ppu_zw810e"
            return {
                "vendor": "ppu",
                "count": max(1, count),
                "mem_gb": mem_gb,
                "name": name,
                "arch": arch,
                "visible_env": "CUDA_VISIBLE_DEVICES",
                "native_ext_backend": "nvcc_cuda",
            }
        except Exception:
            pass

    if shutil.which("npu-smi",path=environment.get('PATH')):
        try:
            r = subprocess.run(["npu-smi", "info", "-l"], capture_output=True, text=True, timeout=5, check=False,env=environment)
            if r.returncode!=0:raise RuntimeError('NPU inventory unavailable')
            cnt_m = re.search(r"Total Count\s*:\s*(\d+)", r.stdout or "")
            vis = environment.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
            vis_cnt = len([x for x in vis.split(",") if x.strip()]) if vis else 0
            r_info = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=5, check=False,env=environment)
            hbm_rows = re.findall(r"\|\s*(?:[0-9A-Fa-f]{4}:[^\n|]+|NA)\s*\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", r_info.stdout or "")
            phy_ids = re.findall(r"\|\s*\d+\s+(\d+)\s+\|\s*[0-9A-Fa-f]{4}:", r_info.stdout or "")
            logical_cnt = len(hbm_rows) if hbm_rows else (len(phy_ids) if phy_ids else (int(cnt_m.group(1)) if cnt_m else 1))
            count = vis_cnt or logical_cnt
            mem_gb = round(float(hbm_rows[0][1]) / 1024.0, 1) if hbm_rows and float(hbm_rows[0][1]) > 0 else 64.0
            name_m = re.search(r"(950\w*|910\w*|Ascend\s*\w+)", r_info.stdout or "", flags=re.IGNORECASE)
            chip = f"Ascend {name_m.group(1)}" if name_m and not name_m.group(1).lower().startswith("ascend") else (name_m and name_m.group(1) or "Ascend NPU")
            return {
                "vendor": "ascend",
                "count": max(1, count),
                "mem_gb": mem_gb,
                "name": chip,
                "arch": chip.replace(" ", "_"),
                "visible_env": "ASCEND_RT_VISIBLE_DEVICES",
                "native_ext_backend": "cpp_ascend",
            }
        except Exception:
            pass

    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
            if lines:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                vis_cnt = len([x for x in vis.split(",") if x.strip()]) if vis else 0
                count = vis_cnt or len(lines)
                parts = [p.strip() for p in lines[0].split(",")]
                gpu_name = parts[0]
                mem_mib = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "").isdigit() else 0
                sm_arch = ""
                cap = ""
                py_probe = _resolve_serving_python(python_bin)
                try:
                    pr = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, timeout=5, check=False)
                    out_lines = [x.strip() for x in (pr.stdout or "").splitlines() if x.strip()]
                    cap = out_lines[-1] if out_lines else ""
                    if not re.match(r"^\d+\.\d+$", cap):
                        pr = subprocess.run([py_probe, "-c", "import torch; c=torch.cuda.get_device_capability(0); print(f'{c[0]}.{c[1]}')"],
                                            capture_output=True, text=True, timeout=15, check=False)
                        cap = (pr.stdout or "").strip().splitlines()[-1] if (pr.stdout or "").strip() else ""
                    if re.match(r"^\d+\.\d+$", cap):
                        sm_arch = f"{cap}a" if cap in ("9.0", "10.0") else cap
                except Exception:
                    cap = ""
                return {
                    "vendor": "nvidia",
                    "count": max(1, count),
                    "name": gpu_name,
                    "mem_gb": round(mem_mib / 1024.0, 1) if mem_mib else 0.0,
                    "arch": f"sm_{sm_arch.replace('.', '')}" if sm_arch else "cuda",
                    "torch_cuda_arch": sm_arch,
                    "visible_env": "CUDA_VISIBLE_DEVICES",
                    "native_ext_backend": "nvcc_cuda",
                }
        except Exception:
            pass

    if shutil.which("rocm-smi"):
        try:
            r = subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=5, check=False)
            gpu_lines = [ln for ln in (r.stdout or "").splitlines() if "GPU[" in ln]
            vis = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
            vis_cnt = len([x for x in vis.split(",") if x.strip()]) if vis else 0
            count = vis_cnt or max(1, len(gpu_lines))
            name = gpu_lines[0].split(":")[-1].strip() if gpu_lines else "AMD Instinct GPU"
            return {
                "vendor": "rocm",
                "count": count,
                "name": name,
                "arch": "rocm",
                "visible_env": "HIP_VISIBLE_DEVICES",
                "native_ext_backend": "hip_rocm",
            }
        except Exception:
            pass

    return {
        "vendor": "generic",
        "count": 1,
        "name": "Generic Accelerator",
        "arch": "generic",
        "visible_env": "CUDA_VISIBLE_DEVICES",
        "native_ext_backend": "cpp",
    }


def detect_engine_kind(engine_dir: pathlib.Path, explicit_kind: str = "") -> str:
    if explicit_kind and explicit_kind != "auto":
        return explicit_kind.strip().lower()
    if (engine_dir / "python" / "sglang").is_dir() or (engine_dir / "sglang").is_dir():
        return "sglang"
    if (
        (engine_dir / "python" / "vllm").is_dir()
        or (engine_dir / "vllm").is_dir()
        or (engine_dir / "python" / "vllm_ascend").is_dir()
        or (engine_dir / "vllm_ascend").is_dir()
    ):
        return "vllm"
    return "sglang"


def prefer_runtime_cuda_evidence(profile: Dict[str, Any], devices: List[Dict[str, Any]]) -> None:
    """Resolve capability evidence using the runtime that actually executes code."""
    if profile.get("vendor") != "nvidia" or not devices:
        return
    caps = {
        f"{dev['capability'][0]}.{dev['capability'][1]}"
        for dev in devices
        if isinstance(dev.get("capability"), list) and len(dev["capability"]) == 2
    }
    if not caps:
        return
    profile.setdefault("initial_reported_arch", profile.get("arch"))
    profile.setdefault("initial_reported_torch_arch", profile.get("torch_cuda_arch"))
    targets = sorted(f"{cap}a" if cap in ("9.0", "10.0") else cap for cap in caps)
    profile["arch"] = (
        "sm_" + targets[0].replace(".", "") if len(targets) == 1 else "cuda_mixed"
    )
    profile["torch_cuda_arch"] = ";".join(targets)
    profile["capability_source"] = "initialized_serving_runtime"
    profile["capability_conflict"] = profile["initial_reported_arch"] != profile["arch"]
    unique = {json.dumps(dev, sort_keys=True): dev for dev in devices}
    profile["cuda_runtime_devices"] = list(unique.values())

