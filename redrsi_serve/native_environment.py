"""Recover native accelerator libraries lost across SSH/login environments.

The Ascend path/OPP discovery follows the mature pod worker's environment
builder. It changes dependency resolution, not model settings or arithmetic.
"""

from __future__ import annotations

import importlib.util
import pathlib
from typing import Dict, Iterable, List, Mapping, Optional


_ASCEND_ENV_PREFIXES = (
    "ASCEND_",
    "ATB_",
    "NPU",
    "HCCL_",
    "LCCL_",
    "TOOLCHAIN_",
    "SOC_VERSION",
    "POD_IP",
    "CMAKE_PREFIX_PATH",
)

_ASCEND_DRIVER_LIB_DIRS = (
    "/usr/local/Ascend/driver/lib64",
    "/usr/local/Ascend/driver/lib64/common",
    "/usr/local/Ascend/driver/lib64/driver",
)

# Alibaba Pingtouge Zhenwu PPU (PPU-ZW810E): the serving container inherits the
# host CUDA-compat PyTorch fork and PPU runtime libraries through PPU_* variables
# plus the SDK library dirs.  These must survive SSH/login env scrubbing just like
# the Ascend prefixes above, otherwise SGLang loses the device at launch time.
_PPU_ENV_PREFIXES = (
    "PPU_",
    "ALIXPU_",
    "PCCL_",
    "PDSH_",
)

_PPU_DRIVER_LIB_DIRS = (
    "/usr/local/PPU_SDK/lib",
    "/usr/local/PPU_SDK/lib64",
    "/opt/pg1/lib",
    "/opt/pg1/lib64",
    "/usr/local/lib",
)

# Baidu Kunlunxin XPU (`P800` / `P800 OAM`): runs `sglang-kunlun` atop `torch_xmlir`,
# `xcudart`, and `BKCL` collective runtime libraries.
_KUNLUN_ENV_PREFIXES = (
    "XPU_",
    "CXPU_",
    "XMLIR_",
    "BKCL_",
    "XCCL_",
    "POD_IP",
)

_KUNLUN_LIB_DIRS = (
    "/opt/sglang-xpu/xcudart/lib",
    "/usr/local/xcudart/lib",
)

_RDMA_PRELOAD_LIB = pathlib.Path("/host-lib64/libhrn5-rdmav34.so")


def merge_paths(*values: Optional[str]) -> str:
    """Concatenate colon-separated path strings while preserving first-seen order."""
    parts: List[str] = []
    for value in values:
        for part in str(value or "").split(":"):
            if part and part not in parts:
                parts.append(part)
    return ":".join(parts)


def _read_pid1_environment() -> Dict[str, str]:
    try:
        raw = pathlib.Path("/proc/1/environ").read_bytes().decode(errors="replace")
        return dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
    except OSError:
        return {}


def _discover_vllm_ascend_roots(
    engine_root: pathlib.Path,
    package_roots: Optional[Iterable[object]],
) -> List[pathlib.Path]:
    roots = [engine_root / "vllm_ascend"]
    if package_roots is not None:
        roots.extend(pathlib.Path(str(root)) for root in package_roots)
        return roots

    try:
        spec = importlib.util.find_spec("vllm_ascend")
        if spec and spec.origin:
            roots.append(pathlib.Path(spec.origin).parent)
    except (ImportError, ValueError):
        pass
    roots.append(pathlib.Path("/vllm-workspace/vllm-ascend/vllm_ascend"))
    return roots


def native_environment(
    environment: Mapping[str, str],
    engine_kind: str,
    engine_root: object,
    pid1_environment: Optional[Mapping[str, str]] = None,
    package_roots: Optional[Iterable[object]] = None,
    ascend_present: Optional[bool] = None,
    ppu_present: Optional[bool] = None,
    kunlun_present: Optional[bool] = None,
) -> Dict[str, str]:
    """Enrich `environment` with Ascend driver / HCCL / OPP, Kunlunxin XPU / BKCL, or PPU runtime library paths."""
    result = dict(environment)
    if ascend_present is None:
        ascend_present = pathlib.Path("/dev/davinci_manager").exists() or bool(
            result.get("ASCEND_VISIBLE_DEVICES")
        )
    if ppu_present is None:
        ppu_present = any(k in result for k in ("PPU_SDK", "PPU_HOME", "PPU_VERSION")) or pathlib.Path(
            "/usr/local/PPU_SDK"
        ).exists()
    if kunlun_present is None:
        kunlun_present = (
            pathlib.Path("/dev/xpuctrl").exists()
            or pathlib.Path("/usr/local/xpu/bin/xpu-smi").is_file()
            or bool(result.get("XPU_VISIBLE_DEVICES") or result.get("CXPU_VISIBLE_DEVICES"))
        )
    if not ascend_present and not ppu_present and not kunlun_present:
        return result

    pid1_env = dict(pid1_environment) if pid1_environment is not None else _read_pid1_environment()
    if ascend_present:
        for key, value in pid1_env.items():
            if key.startswith(_ASCEND_ENV_PREFIXES):
                result.setdefault(key, value)
    if ppu_present:
        for key, value in pid1_env.items():
            if key.startswith(_PPU_ENV_PREFIXES):
                result.setdefault(key, value)
    if kunlun_present:
        for key, value in pid1_env.items():
            if key.startswith(_KUNLUN_ENV_PREFIXES):
                result.setdefault(key, value)

    for key in ("LD_LIBRARY_PATH", "PATH", "PYTHONPATH"):
        result[key] = merge_paths(pid1_env.get(key), result.get(key))

    if kunlun_present:
        if pathlib.Path("/usr/local/xpu/bin").is_dir():
            result["PATH"] = merge_paths(result.get("PATH"), "/usr/local/xpu/bin")
        xpu_libs: List[str] = [p for p in _KUNLUN_LIB_DIRS if pathlib.Path(p).is_dir()]
        try:
            spec = importlib.util.find_spec("torch_xmlir")
            if spec and spec.origin:
                xmlir_dir = pathlib.Path(spec.origin).resolve().parent
                xpu_libs.append(str(xmlir_dir))
                if (xmlir_dir / "lib").is_dir():
                    xpu_libs.append(str(xmlir_dir / "lib"))
        except (ImportError, ValueError):
            pass
        if xpu_libs:
            result["LD_LIBRARY_PATH"] = merge_paths(*xpu_libs, result.get("LD_LIBRARY_PATH"))

    if ppu_present:
        ppu_libs = [path for path in _PPU_DRIVER_LIB_DIRS if pathlib.Path(path).is_dir()]
        if ppu_libs:
            result["LD_LIBRARY_PATH"] = merge_paths(*ppu_libs, result.get("LD_LIBRARY_PATH"))

    driver_libs = [path for path in _ASCEND_DRIVER_LIB_DIRS if pathlib.Path(path).is_dir()]
    if driver_libs:
        result["LD_LIBRARY_PATH"] = merge_paths(*driver_libs, result.get("LD_LIBRARY_PATH"))

    if _RDMA_PRELOAD_LIB.is_file():
        result["LD_PRELOAD"] = merge_paths(str(_RDMA_PRELOAD_LIB), result.get("LD_PRELOAD"))

    pod_ip = (result.get("POD_IP") or pid1_env.get("POD_IP") or "").strip()
    if pod_ip:
        result.setdefault("VLLM_HOST_IP", pod_ip)
        result.setdefault("HCCL_IF_IP", pod_ip)

    if pathlib.Path("/sys/class/net/eth0").exists():
        for net_key in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
            result.setdefault(net_key, "eth0")

    if engine_kind != "vllm":
        return result

    libraries: List[str] = []
    vendors: List[str] = []
    for root in _discover_vllm_ascend_roots(pathlib.Path(str(engine_root)), package_roots):
        if (root / "lib").is_dir():
            libraries.append(str(root / "lib"))
        vendor_root = root / "_cann_ops_custom" / "vendors"
        if vendor_root.is_dir():
            for vendor in sorted(vendor_root.iterdir()):
                if not vendor.is_dir():
                    continue
                vendors.append(str(vendor))
                op_lib = vendor / "op_api" / "lib"
                if op_lib.is_dir():
                    libraries.append(str(op_lib))

    result["ASCEND_CUSTOM_OPP_PATH"] = merge_paths(*vendors, result.get("ASCEND_CUSTOM_OPP_PATH"))
    result["LD_LIBRARY_PATH"] = merge_paths(*libraries, result.get("LD_LIBRARY_PATH"))
    return result
