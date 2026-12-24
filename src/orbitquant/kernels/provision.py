"""Where the native libraries come from.

Platform wheels of OrbitQuant carry the libraries in ``orbitquant/_native``. The pure Python wheel,
the source distribution and repository checkouts do not; there ``orbitquant kernels-install``
compiles them from the bundled sources into the user's cache. Nothing is downloaded at run time.

A library is looked up in this order:

1. the directory named by ``ORBITQUANT_NATIVE_DIR``,
2. the cache (``ORBITQUANT_KERNELS_CACHE``, default ``~/.cache/orbitquant/kernels``), only for
   libraries built from exactly the sources of this installation,
3. ``orbitquant/_native`` of the installed wheel.

A process cannot load two copies of a library, so the compiled one comes first: it is there because
the user asked for it, for example on a GPU that the wheel has no code for.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import torch

BACKENDS = ("cpu", "cuda")
TORCH_MINIMUM = (2, 10)
# The CUDA library has code for these GPU generations and newer ones of the same line.
CUDA_MINIMUM_CAPABILITY = (7, 0)

_SOURCE_SUFFIXES = {".cpp", ".cu", ".cuh", ".h", ".metal", ".txt"}
_SOURCE_DIRECTORIES = (
    "torch-ext",
    "orbitquant_packed_matmul_cpu",
    "orbitquant_packed_matmul_cuda",
    "orbitquant_stq/include",
    "orbitquant_stq/src",
)
_LOADED: dict[str, Path] = {}
_LOAD_ERRORS: dict[str, str] = {}


def _torch_version() -> tuple[int, int]:
    match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    return (0, 0) if match is None else (int(match.group(1)), int(match.group(2)))


def _library_name(backend: str) -> str:
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    return f"orbitquant_{backend}{suffix}"


def kernel_source_root() -> Path | None:
    """Sources of the native kernels: the repository checkout, else the copy in the wheel."""
    package = Path(__file__).resolve().parents[1]
    for root in (
        package.parents[1] / "native-kernels" / "orbitquant-packed-matmul",
        package / "_kernel_src",
    ):
        if (root / "CMakeLists.txt").is_file():
            return root
    return None


@cache
def _source_digest() -> str | None:
    root = kernel_source_root()
    if root is None:
        return None
    files = [root / "CMakeLists.txt"]
    for directory in _SOURCE_DIRECTORIES:
        files += [path for path in (root / directory).rglob("*") if path.suffix in _SOURCE_SUFFIXES]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda path: path.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def cache_directory() -> Path | None:
    """Directory of the libraries compiled from the sources of this installation."""
    digest = _source_digest()
    if digest is None:
        return None
    override = os.environ.get("ORBITQUANT_KERNELS_CACHE")
    root = Path(override).expanduser() if override else Path.home() / ".cache/orbitquant/kernels"
    return root / "native" / digest


def _library_directories() -> list[Path]:
    override = os.environ.get("ORBITQUANT_NATIVE_DIR")
    directories = [Path(override).expanduser()] if override else []
    cached = cache_directory()
    if cached is not None:
        directories.append(cached)
    return [*directories, Path(__file__).resolve().parents[1] / "_native"]


def library_candidates(backend: str) -> list[Path]:
    """The ``cpu`` or ``cuda`` libraries of this machine for this PyTorch, in the order of use."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown native backend {backend!r}")
    if _torch_version() < TORCH_MINIMUM:
        return []
    name = _library_name(backend)
    return [path for path in (root / name for root in _library_directories()) if path.is_file()]


def find_library(backend: str) -> Path | None:
    return next(iter(library_candidates(backend)), None)


def load_library(backend: str) -> bool:
    """Load the first library that works: one that does not falls back to the next."""
    for library in library_candidates(backend):
        try:
            torch.ops.load_library(str(library))
        except OSError as error:
            # PyTorch wraps the message of the system loader, which names what is missing.
            _LOAD_ERRORS[backend] = f"{library} failed to load: {error.__cause__ or error}"
        else:
            _LOADED[backend] = library
            return True
    return False


def reject_library(backend: str, reason: str) -> None:
    """Record why the loaded library does not work on this machine."""
    _LOAD_ERRORS[backend] = f"{_LOADED.pop(backend)} {reason}"


def library_detail(backend: str) -> str:
    """The library in use, or why there is none."""
    if backend in _LOADED:
        return str(_LOADED[backend])
    if backend in _LOAD_ERRORS:
        return _LOAD_ERRORS[backend]
    if _torch_version() < TORCH_MINIMUM:
        minimum = ".".join(map(str, TORCH_MINIMUM))
        return f"it needs torch>={minimum}, found torch {torch.__version__}; upgrade PyTorch"
    if backend == "cuda" and torch.version.cuda is None:
        return f"torch {torch.__version__} is built without CUDA"
    if backend == "cuda" and torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability < CUDA_MINIMUM_CAPABILITY:
            found, minimum = (".".join(map(str, v)) for v in (capability, CUDA_MINIMUM_CAPABILITY))
            return f"it needs a GPU of compute capability {minimum}, found {found}"
    library = find_library(backend)
    if library is not None:
        return str(library)
    from orbitquant import __version__

    return (
        "this installation has no compiled library. Install a platform wheel (`pip install "
        f"--force-reinstall --no-deps --only-binary orbitquant orbitquant=={__version__}`) or "
        "compile it with `orbitquant kernels-install`"
    )


def _run(command: list[str]) -> None:
    # Compilers may print messages in another encoding than the one of the locale.
    result = subprocess.run(
        command, capture_output=True, text=True, errors="replace", check=False
    )
    if result.returncode != 0:
        output = (result.stdout + result.stderr)[-4000:]
        raise RuntimeError(f"`{' '.join(command)}` failed:\n{output}")


def build_libraries(*, cuda: bool | None = None) -> Path:
    """Compile the native libraries into the cache.

    It needs CMake, a C++17 compiler and, for CUDA, nvcc. By default the CUDA library is built when
    PyTorch has CUDA, for the GPU generations of this machine only.
    """
    source = kernel_source_root()
    destination = cache_directory()
    if source is None or destination is None:
        raise RuntimeError("the native kernel sources are missing; reinstall orbitquant")
    if _torch_version() < TORCH_MINIMUM:
        raise RuntimeError(library_detail("cpu"))
    cmake = shutil.which("cmake")
    if cmake is None:
        raise RuntimeError("CMake is required: `pip install cmake`")
    if cuda is None:
        cuda = torch.version.cuda is not None
    if cuda and shutil.which("nvcc") is None:
        raise RuntimeError(
            "nvcc is required for the CUDA library: install the CUDA toolkit, or compile only the "
            "CPU library with `orbitquant kernels-install --cpu-only`"
        )
    try:
        destination.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=destination).close()
    except OSError as error:
        raise RuntimeError(
            f"cannot write to {destination} ({error}); set ORBITQUANT_KERNELS_CACHE to another "
            "directory"
        ) from error
    with tempfile.TemporaryDirectory(prefix="orbitquant-build-") as work:
        configure = [
            cmake,
            "-S",
            str(source),
            "-B",
            f"{work}/build",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DORBITQUANT_TORCH_DIR={Path(torch.__file__).parent.as_posix()}",
            f"-DORBITQUANT_CUDA={'ON' if cuda else 'OFF'}",
        ]
        if cuda and torch.cuda.is_available():
            generations = {
                "{}{}".format(*torch.cuda.get_device_capability(index))
                for index in range(torch.cuda.device_count())
            }
            configure.append(f"-DORBITQUANT_CUDA_ARCHITECTURES={';'.join(sorted(generations))}")
        _run(configure)
        _run([cmake, "--build", f"{work}/build", "--config", "Release", "--parallel", "2"])
        install = [cmake, "--install", f"{work}/build", "--config", "Release"]
        _run([*install, "--prefix", f"{work}/out"])
        for library in Path(f"{work}/out").iterdir():
            # Replace in one step: another process may have the old file loaded.
            staged = destination / f".{library.name}.{os.getpid()}"
            shutil.copyfile(library, staged)
            os.replace(staged, destination / library.name)
    return destination


def provision_status() -> dict[str, Any]:
    """The native libraries that this process loads, for ``orbitquant kernels-status``."""
    from orbitquant.kernels.native_ops import supports_device

    root = kernel_source_root()
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torch_minimum": ".".join(map(str, TORCH_MINIMUM)),
        "libraries": {
            backend: str(_LOADED[backend]) if supports_device(backend) else None
            for backend in BACKENDS
        },
        "detail": {backend: library_detail(backend) for backend in BACKENDS},
        "search_path": [str(path) for path in _library_directories()],
        "sources": None if root is None else str(root),
    }
