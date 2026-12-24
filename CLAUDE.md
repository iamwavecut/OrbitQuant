# CLAUDE.md

Guidance for coding agents working in this repository (OrbitQuant: calibration-free
post-training quantizer for transformer linear projections).

## Environment

```bash
uv sync --extra hf --extra dev
```

- Tests: `uv run pytest -ra`
- Lint: `uv run ruff check .` (line-length 100)

## Formatting

- NEVER mass-reformat. `ruff format .` is forbidden: the tree has historical
  formatting drift and a blanket reformat produces unreviewable diffs.
- Format only the lines you touch.

## Gates Before Claiming Done

Run all of these and confirm they pass:

```bash
uv run ruff check .
uv run pytest -ra
scripts/run_paper_methodology_checks.sh
scripts/run_hf_compat_checks.sh --mode all
```

Backend gates (run on matching hardware only):

```bash
scripts/run_cuda_kernel_checks.sh                          # CUDA host
PYTHON_BIN="$(uv python find)" scripts/run_mps_kernel_checks.sh   # Apple Silicon
```

The MPS gate requires bash >= 4; on macOS use `/opt/homebrew/bin/bash`.

## Native Kernels

The sources live in `native-kernels/orbitquant-packed-matmul`. CMake builds two libraries from
them, `orbitquant_cpu` and `orbitquant_cuda`, which ship inside the platform wheels of `orbitquant`
(`hatch_build.py`, `.github/workflows/wheels.yml`). The Metal shader is compiled at run time.

- Use only the LibTorch stable ABI (`torch/csrc/stable`, `torch/headeronly`): one binary must
  work with every PyTorch from 2.10 on. `tests/test_native_kernel_package.py` checks the headers.
- Local build into the user's cache: `uv run orbitquant kernels-install`.
- Linux wheel: `scripts/build_linux_wheel.sh` inside the `manylinux_2_28` image.
- Never commit build output (`build/`, `dist/`, libraries).

## Documentation Policy

- Docs describe the current artifact and user contract only. No development
  chronicles, no raw logs.
- The source of truth for backend status is
  `orbitquant.kernels.dispatch.backend_capabilities()`; the audited backend
  contract is `docs/kernel-audit.md`.

## Hard Boundaries

- Hugging Face Kernel Hub publication is OUT OF SCOPE. Never post there.
- Do not commit, push, or publish anything without explicit operator instruction.
