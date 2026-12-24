#!/usr/bin/env bash
# Installs the platform wheel from dist/ next to one PyTorch and tests it away from the checkout.
#   scripts/test_installed_wheel.sh ["==2.10.0"] [index URL]
# Without arguments it takes the newest PyTorch of PyPI.
set -euo pipefail

TORCH="torch${1:-}"
INDEX="${2:-}"
WORK_DIR="$(mktemp -d)"
python=bin/python
if [[ "${OS:-}" == Windows_NT ]]; then
  WORK_DIR="$(cygpath -m "$WORK_DIR")"
  python=Scripts/python
  # PyTorch 2.16 for Windows crashes in its own BF16 products on some CPUs with AMX.
  export ONEDNN_MAX_CPU_ISA=AVX512_CORE
fi
trap 'rm -rf "$WORK_DIR" || true' EXIT

export UV_PYTHON="$WORK_DIR/venv"
python="$UV_PYTHON/$python"
uv venv -q --python 3.12 "$UV_PYTHON"
uv pip install "$TORCH" ${INDEX:+--index-url "$INDEX"}
uv pip install dist/*.whl pytest psutil

# Away from the checkout, so that only the installed package is importable.
mkdir -p "$WORK_DIR/work/integration"
cp -R native-kernels/orbitquant-packed-matmul/tests scripts/check_installed_wheel.py "$WORK_DIR/work"
cp tests/{conftest,test_stq,test_adaln_rtn,test_orbit_linear,test_paper_reference_oracle}.py \
  "$WORK_DIR/work/integration"
cd "$WORK_DIR/work"
"$python" check_installed_wheel.py
"$python" -m pytest -q -ra -p no:cacheprovider tests integration
cd "$OLDPWD"
