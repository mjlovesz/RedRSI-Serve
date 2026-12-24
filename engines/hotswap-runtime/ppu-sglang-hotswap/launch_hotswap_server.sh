#!/usr/bin/env bash
# Standalone launcher for RSI-Adapted SGLang Hot-Swap Base Engine on PPU (PPU-ZW810E).
# PPU is exposed through a CUDA-compat torch.cuda layer; PPU_* runtime env vars and
# SDK library dirs must be preserved (RedRSI native_environment() restores them too).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${SCRIPT_DIR}/engine_hotswap}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/model}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
PYTHON_BIN="${PYTHON_BIN:-$(which python3)}"
HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
CMD_DIR="${CMD_DIR:-/tmp/redrsi-hotswap-cmd-ppu}"
mkdir -p "${CMD_DIR}"

# Keep PPU runtime libraries discoverable (CUDA-compat fork loads them via LD_LIBRARY_PATH).
if [ -n "${PPU_HOME:-}" ]; then
  export LD_LIBRARY_PATH="${PPU_HOME}/lib:${PPU_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi
if [ -n "${PPU_SDK:-}" ]; then
  export LD_LIBRARY_PATH="${PPU_SDK}/lib:${PPU_SDK}/lib64:${LD_LIBRARY_PATH:-}"
fi

if [ ! -d "${TARGET_ENGINE_DIR}" ]; then
  TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR}" bash "${SCRIPT_DIR}/install_hotswap_engine.sh"
fi

export OPEN_RSI_V12_HOT_HOOK=1
export OPEN_RSI_V12_CMD_DIR="${CMD_DIR}"
export PYTHONPATH="${HOOK_DIR}:${TARGET_ENGINE_DIR}/python:${TARGET_ENGINE_DIR}:${REDRSI_ROOT}:${PYTHONPATH:-}"
echo "[ppu] device check: $(command -v ppu-smi >/dev/null 2>&1 && ppu-smi -L | head -1 || echo 'ppu-smi not found')" >&2
exec "${PYTHON_BIN}" -m sglang.launch_server --model-path "${MODEL_PATH}" --host "${HOST}" --port "${PORT}" "$@"
