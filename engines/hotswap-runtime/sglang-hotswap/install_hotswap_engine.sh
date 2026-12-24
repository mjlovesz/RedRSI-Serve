#!/usr/bin/env bash
# One-click installer for RSI-Adapted & Accelerated SGLang Hot-Swap Base Engine
# Snapshots the container's ABI-matched local `sglang` (or clones public upstream) into an
# isolated worktree and applies RedRSI-Serve hot-swap hooks + lossless base optimizations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${1:-${SCRIPT_DIR}/engine_hotswap}}"
SOURCE_ENGINE_REPO="${SOURCE_ENGINE_REPO:-}"
PREFER_LOCAL_PKG="${PREFER_LOCAL_PKG:-1}"
REDRSI_MINIMAL_BASE="${REDRSI_MINIMAL_BASE:-0}"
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
elif [ "${PREFER_LOCAL_PKG}" = "1" ] && "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)" 2>/dev/null; then
  echo "[1/3] Snapshotting ABI-matched local 'sglang' from ${PYTHON_BIN} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  "${PYTHON_BIN}" -c "
import importlib.util, pathlib, shutil, subprocess
spec = importlib.util.find_spec('sglang')
pkg_dir = pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()
dst_root = pathlib.Path(r'''${TARGET_ENGINE_DIR}''').resolve()
dst_pkg = dst_root / 'python' / 'sglang'
dst_pkg.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(pkg_dir, dst_pkg, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
subprocess.run(['git', 'init', '-q'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.email', 'redrsi@local'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.name', 'RedRSI-Serve'], cwd=dst_root, check=True)
subprocess.run(['git', 'add', '-A'], cwd=dst_root, check=True)
subprocess.run(['git', 'commit', '-qm', 'baseline: unified ABI-matched snapshot of installed sglang'], cwd=dst_root, check=True)
print('  Snapshotted installed sglang package:', pkg_dir)
"
elif command -v timeout >/dev/null 2>&1 && timeout 4 git ls-remote --heads "${UPSTREAM_URL}" >/dev/null 2>&1; then
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --depth 1 "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
elif command -v curl >/dev/null 2>&1 && curl -fsSI --connect-timeout 3 --max-time 4 "https://github.com/sgl-project/sglang" >/dev/null 2>&1; then
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --depth 1 "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
else
  echo "ERROR: sglang is not installed in ${PYTHON_BIN} and GitHub is unreachable; pass --source-repo <local_git_dir> or --python-bin <serving_python>" >&2
  exit 1
fi

echo "[2/3] Applying RedRSI-Serve hot-swap runtime & lossless base optimizations ..."
PYTHONPATH="${REDRSI_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -c "
import pathlib, subprocess
from redrsi_serve.base_optimizations import apply_base_engine_optimizations
from redrsi_serve.engine_taxonomy import patch_sglang_source_for_hot_reload

root = pathlib.Path(r'''${TARGET_ENGINE_DIR}''').resolve()
res_hot = patch_sglang_source_for_hot_reload(root)
print('  Applied AST-verified SGLang hot-reload hooks:', res_hot)
if (root / '.git').exists() and res_hot.get('patched_files'):
    subprocess.run(['git', 'add', '--', *res_hot['patched_files']], cwd=root, check=True)
    subprocess.run(['git', 'commit', '-qm', 'openrsi: enable native SGLang hot-swap hooks'], cwd=root, check=False)

if '''${REDRSI_MINIMAL_BASE}''' != '1':
    res_opt = apply_base_engine_optimizations(root, engine_kind='sglang', vendor='nvidia')
    print('  Applied AST-verified SGLang lossless base optimizations:', res_opt)
    if (root / '.git').exists() and res_opt.get('patched_files'):
        subprocess.run(['git', 'add', '--', *res_opt['patched_files']], cwd=root, check=True)
        subprocess.run(['git', 'commit', '-qm', 'openrsi: apply verified SGLang lossless base optimizations'], cwd=root, check=False)
"

HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
mkdir -p "${HOOK_DIR}"
cat > "${HOOK_DIR}/sitecustomize.py" <<'PYEOF'
import os, sys
if os.environ.get("OPEN_RSI_V12_HOT_HOOK") == "1":
    try:
        import redrsi_serve.sglang_hot_hook  # Registers all-rank ZMQ hot-swap finder
    except Exception:
        pass
PYEOF

echo "[3/3] Ready! Optimized hot-swap engine prepared at: ${TARGET_ENGINE_DIR}"
echo ""
echo "Run RedRSI-Serve autonomous optimization in one command:"
echo "  ./redrsi-serve start --model /path/to/model --engine-src ${TARGET_ENGINE_DIR} --engine-kind sglang"
