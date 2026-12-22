#!/usr/bin/env bash
# Standalone launcher for RSI-Adapted SGLang Hot-Swap Base Engine on Kunlunxin XPU (P800).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${SCRIPT_DIR}/engine_hotswap}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
CMD_DIR="${CMD_DIR:-/tmp/redrsi-hotswap-cmd-kunlun}"
mkdir -p "${CMD_DIR}"

if [ ! -d "${TARGET_ENGINE_DIR}" ]; then
  TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR}" bash "${SCRIPT_DIR}/install_hotswap_engine.sh"
fi

# Strip conflicting container NVIDIA CUDA paths so Kunlun `xcudart` shim binds cleanly
CLEAN_LD=""
IFS=':' read -ra _LD_PARTS <<< "${LD_LIBRARY_PATH:-}"
for _p in "${_LD_PARTS[@]}"; do
  if [ -n "${_p}" ] && [[ "${_p}" != *"/usr/local/nvidia"* ]] && [[ "${_p}" != *"/usr/local/cuda"* ]] && [ "${_p}" != "/usr/local/xpu/so" ]; then
    CLEAN_LD="${CLEAN_LD:+${CLEAN_LD}:}${_p}"
  fi
done
for _xlib in /opt/sglang-xpu/xcudart/lib /usr/local/xcudart/lib; do
  if [ -d "${_xlib}" ]; then
    CLEAN_LD="${_xlib}${CLEAN_LD:+:${CLEAN_LD}}"
  fi
done
export LD_LIBRARY_PATH="${CLEAN_LD}"

export XPU_VISIBLE_DEVICES="${XPU_VISIBLE_DEVICES:-${CXPU_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
export CUDA_VISIBLE_DEVICES="${XPU_VISIBLE_DEVICES}"
export SGLANG_IS_FLASHINFER_AVAILABLE="${SGLANG_IS_FLASHINFER_AVAILABLE:-False}"
export XMLIR_FORCE_USE_XPU_GRAPH="${XMLIR_FORCE_USE_XPU_GRAPH:-1}"
export XPU_USE_FAST_SWIGLU="${XPU_USE_FAST_SWIGLU:-1}"
export XPU_USE_DEFAULT_CTX="${XPU_USE_DEFAULT_CTX:-1}"
export XMLIR_ENABLE_FAST_FC="${XMLIR_ENABLE_FAST_FC:-1}"
export XMLIR_CUDNN_ENABLED="${XMLIR_CUDNN_ENABLED:-1}"
export CUDA_GRAPH_OPTIMIZE_STREAM="${CUDA_GRAPH_OPTIMIZE_STREAM:-1}"

export OPEN_RSI_V12_HOT_HOOK=1
export OPEN_RSI_V12_CMD_DIR="${CMD_DIR}"
export PYTHONPATH="${HOOK_DIR}:${TARGET_ENGINE_DIR}/python:${TARGET_ENGINE_DIR}:${REDRSI_ROOT}:${PYTHONPATH:-}"
echo "[kunlun] device check: $(LD_LIBRARY_PATH='' xpu-smi 2>/dev/null | grep -E 'P800|XPU-SMI' | head -2 | tr '\n' ' ' || echo 'xpu-smi checked')" >&2
exec "${PYTHON_BIN}" -m sglang.launch_server --model-path "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" --attention-backend kunlun "$@"
