#!/usr/bin/env bash
# One-click installer for RSI-Adapted SGLang Hot-Swap Base Engine on Alibaba PPU (PPU-ZW810E).
# PPU pods are typically offline: prefer a local SOURCE_ENGINE_REPO or snapshot the
# installed PPU SGLang package (which carries the xpu_graph/XPUGraph backend).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${1:-${SCRIPT_DIR}/engine_hotswap}}"
SOURCE_ENGINE_REPO="${SOURCE_ENGINE_REPO:-}"
UPSTREAM_URL="https://github.com/sgl-project/sglang.git"
if [ -z "${PYTHON_BIN:-}" ]; then
  for cand in /opt/sglang/bin/python /opt/sglang/bin/python3 /usr/local/python3.*/bin/python3 "$(command -v python3 || true)"; do
    if [ -n "${cand}" ] && [ -x "${cand}" ] && "${cand}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)" 2>/dev/null; then
      PYTHON_BIN="${cand}"
      break
    fi
  done
fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

if [ -n "${SOURCE_ENGINE_REPO}" ] && [ -d "${SOURCE_ENGINE_REPO}/.git" ]; then
  echo "[1/3] Cloning isolated worktree from local repo ${SOURCE_ENGINE_REPO} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --shared "${SOURCE_ENGINE_REPO}" "${TARGET_ENGINE_DIR}"
elif command -v timeout >/dev/null 2>&1 && timeout 4 git ls-remote --heads "${UPSTREAM_URL}" >/dev/null 2>&1; then
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --depth 1 "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
elif command -v curl >/dev/null 2>&1 && curl -fsSI --connect-timeout 3 --max-time 4 "https://github.com/sgl-project/sglang" >/dev/null 2>&1; then
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --depth 1 "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
else
  echo "[1/3] GitHub unreachable (offline PPU pod); snapshotting locally installed 'sglang' from ${PYTHON_BIN} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  "${PYTHON_BIN}" -c "
import importlib.util, pathlib, shutil, subprocess, sys
spec = importlib.util.find_spec('sglang')
if not spec or not spec.submodule_search_locations:
    sys.exit('ERROR: sglang is not installed in ' + sys.executable + '; pass --source-repo <local_git_dir> or --python-bin <serving_python>')
pkg_dir = pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()
dst_root = pathlib.Path(r'''${TARGET_ENGINE_DIR}''').resolve()
dst_pkg = dst_root / 'python' / 'sglang'
dst_pkg.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(pkg_dir, dst_pkg, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
subprocess.run(['git', 'init', '-q'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.email', 'redrsi@local'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.name', 'RedRSI-Serve'], cwd=dst_root, check=True)
subprocess.run(['git', 'add', '-A'], cwd=dst_root, check=True)
subprocess.run(['git', 'commit', '-qm', 'baseline: offline snapshot of installed PPU sglang package'], cwd=dst_root, check=True)
print('  Snapshotted installed PPU sglang package:', pkg_dir)
"
fi

echo "[2/3] Applying RedRSI-Serve hot-swap runtime adaptations (PPU CUDA-compat)..."
PYTHONPATH="${REDRSI_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -c "
import pathlib
from redrsi_serve.engine_taxonomy import patch_sglang_source_for_hot_reload
res = patch_sglang_source_for_hot_reload(pathlib.Path(r'''${TARGET_ENGINE_DIR}'''))
print('  Applied AST-verified SGLang hot-reload hooks:', res)
"

HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
mkdir -p "${HOOK_DIR}"
cat > "${HOOK_DIR}/sitecustomize.py" <<'PYEOF'
import os
if os.environ.get("OPEN_RSI_V12_HOT_HOOK") == "1":
    try:
        import redrsi_serve.sglang_hot_hook  # Registers all-rank ZMQ hot-swap finder
    except Exception:
        pass
PYEOF

echo "[3/3] Ready! Hot-swap engine prepared at: ${TARGET_ENGINE_DIR}"
echo ""
echo "Run RedRSI-Serve autonomous optimization in one command (PPU vendor auto-detected via ppu-smi):"
echo "  ./redrsi-serve start --model /path/to/model --engine-src ${TARGET_ENGINE_DIR} --engine-kind sglang"
