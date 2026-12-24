#!/usr/bin/env bash
# Builds the Linux platform wheel into dist/. Run it in the manylinux_2_28 image
# of the wanted architecture, with the repository as the current directory.
set -euo pipefail

CUDA_VERSION="${ORBITQUANT_CUDA_VERSION:-12.9}"
BUILD_TORCH="${ORBITQUANT_BUILD_TORCH:-2.10.0}"
WORK_DIR="$(mktemp -d)"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) CUDA_REPO=x86_64 ;;
  aarch64) CUDA_REPO=sbsa ;;
  *) echo "unsupported architecture $ARCH" >&2; exit 1 ;;
esac

curl -fsSL -o /etc/yum.repos.d/cuda.repo \
  "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/$CUDA_REPO/cuda-rhel8.repo"
dnf install -y -q "cuda-nvcc-${CUDA_VERSION/./-}" "cuda-cudart-devel-${CUDA_VERSION/./-}" \
  gcc-toolset-13-gcc-c++ >/dev/null
# shellcheck disable=SC1091
set +u && source /opt/rh/gcc-toolset-13/enable && set -u
export PATH="/usr/local/cuda-$CUDA_VERSION/bin:$PATH"

/opt/python/cp312-cp312/bin/python -m venv "$WORK_DIR/venv"
PYTHON="$WORK_DIR/venv/bin/python"
"$PYTHON" -m pip install -q "torch==$BUILD_TORCH" --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install -q cmake ninja build auditwheel patchelf
export PATH="$WORK_DIR/venv/bin:$PATH"

cmake -G Ninja -S native-kernels/orbitquant-packed-matmul -B "$WORK_DIR/build" \
  -DORBITQUANT_TORCH_DIR="$("$PYTHON" -c 'import importlib.util as u; print(u.find_spec("torch").submodule_search_locations[0])')" \
  -DORBITQUANT_CUDA=ON
cmake --build "$WORK_DIR/build" --parallel "${ORBITQUANT_BUILD_JOBS:-2}"
cmake --install "$WORK_DIR/build" --prefix "$WORK_DIR/libraries"

ORBITQUANT_WHEEL_LIBRARIES="$WORK_DIR/libraries" ORBITQUANT_WHEEL_PLATFORM="linux_$ARCH" \
  "$PYTHON" -m build --wheel --outdir "$WORK_DIR/wheel"
"$PYTHON" -m auditwheel repair --plat "manylinux_2_28_$ARCH" --wheel-dir dist \
  --exclude libtorch.so --exclude libtorch_cpu.so --exclude libtorch_cuda.so --exclude libc10.so \
  "$WORK_DIR"/wheel/*.whl
rm -rf "$WORK_DIR"
ls -l dist
