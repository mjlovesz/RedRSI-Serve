#!/usr/bin/env bash
# One-click installer for RSI-Adapted SGLang Hot-Swap & Accelerated Base Engine on Kunlunxin XPU (P800).
# Snapshots both `sglang` and `sglang_kunlun` (when installed) into an isolated git worktree,
# applies AST-verified hot-swap hooks + Day-0 Kunlun XPU C++ / Static-Graph optimizations,
# and chains downstream OOT `sitecustomize.py` hooks cleanly.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REDRSI_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${1:-${SCRIPT_DIR}/engine_hotswap}}"
SOURCE_ENGINE_REPO="${SOURCE_ENGINE_REPO:-}"
REDRSI_MINIMAL_BASE="${REDRSI_MINIMAL_BASE:-0}"
UPSTREAM_URL="https://github.com/sgl-project/sglang.git"
if [ -z "${PYTHON_BIN:-}" ]; then
  for cand in /opt/sglang-xpu/bin/python /opt/sglang-xpu/bin/python3 /opt/sglang/bin/python /opt/sglang/bin/python3 /usr/local/python3.*/bin/python3 "$(command -v python3 || true)"; do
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
elif "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)" 2>/dev/null; then
  echo "[1/3] Snapshotting locally installed 'sglang' (+ 'sglang_kunlun') from ${PYTHON_BIN} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  "${PYTHON_BIN}" -c "
import importlib.util, pathlib, shutil, subprocess, sys
dst_root = pathlib.Path(r'''${TARGET_ENGINE_DIR}''').resolve()
copied = []
for pkg in ('sglang', 'sglang_kunlun'):
    spec = importlib.util.find_spec(pkg)
    if not spec or not spec.submodule_search_locations:
        if pkg == 'sglang':
            sys.exit('ERROR: sglang is not installed in ' + sys.executable)
        continue
    pkg_dir = pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()
    dst_pkg = dst_root / 'python' / pkg
    dst_pkg.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(pkg_dir, dst_pkg, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    copied.append((pkg, str(pkg_dir)))
    sc_cand = pkg_dir.parent / 'sitecustomize.py'
    if pkg == 'sglang_kunlun' and sc_cand.is_file():
        shutil.copy2(sc_cand, dst_root / 'python' / 'sitecustomize.py')
subprocess.run(['git', 'init', '-q'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.email', 'redrsi@local'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.name', 'RedRSI-Serve'], cwd=dst_root, check=True)
subprocess.run(['git', 'add', '-A'], cwd=dst_root, check=True)
subprocess.run(['git', 'commit', '-qm', 'baseline: snapshot of installed Kunlunxin P800 sglang + sglang_kunlun packages'], cwd=dst_root, check=True)
print('  Snapshotted packages:', copied)
"
else
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --depth 1 "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
fi

echo "[2/3] Applying RedRSI-Serve hot-swap runtime & Day-0 Kunlun XPU base optimizations ..."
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
    res_opt = apply_base_engine_optimizations(root, engine_kind='sglang', vendor='kunlun')
    print('  Applied AST-verified Kunlun P800 lossless base optimizations:', res_opt)
    if (root / '.git').exists() and res_opt.get('patched_files'):
        subprocess.run(['git', 'add', '--', *res_opt['patched_files']], cwd=root, check=True)
        subprocess.run(['git', 'commit', '-qm', 'openrsi: apply verified Kunlun P800 lossless base optimizations'], cwd=root, check=False)
"

HOOK_DIR="${TARGET_ENGINE_DIR}/.redrsi_hook_site"
mkdir -p "${HOOK_DIR}"
cat > "${HOOK_DIR}/sitecustomize.py" <<'PYEOF'
import importlib.util
import os
import sys

_hd = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("OPEN_RSI_V12_HOT_HOOK") == "1":
    try:
        import redrsi_serve.sglang_hot_hook  # Registers all-rank ZMQ hot-swap finder
    except Exception:
        pass

# Chain-load downstream OOT platform sitecustomize.py (e.g., sglang-kunlun)
for _p in list(sys.path):
    if not _p or os.path.abspath(_p) == _hd:
        continue
    _cand = os.path.join(_p, "sitecustomize.py")
    if os.path.isfile(_cand):
        try:
            _sp = importlib.util.spec_from_file_location("_orsi_chained_sitecustomize", _cand)
            if _sp and _sp.loader:
                _mod = importlib.util.module_from_spec(_sp)
                _sp.loader.exec_module(_mod)
        except Exception:
            pass
        break
PYEOF

echo "[3/3] Ready! Kunlunxin P800 optimized hot-swap engine prepared at: ${TARGET_ENGINE_DIR}"
echo ""
echo "Run RedRSI-Serve autonomous optimization in one command (Kunlunxin P800 auto-detected via xpu-smi):"
echo "  ./redrsi-serve start --model /path/to/model --engine-src ${TARGET_ENGINE_DIR} --engine-kind sglang"
