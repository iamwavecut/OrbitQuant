from __future__ import annotations

import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest


def _tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [Path(line) for line in result.stdout.splitlines() if line]


def test_wheel_distribution_contains_only_the_python_runtime_package() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/orbitquant"
    ]


def test_source_distribution_keeps_kernel_source_without_generated_artifacts() -> None:
    tracked = _tracked_files()
    tracked_strings = {path.as_posix() for path in tracked}

    required_source_paths = {
        "scripts/run_cuda_kernel_checks.sh",
        "scripts/run_mps_kernel_checks.sh",
        "scripts/verify_hf_kernel_model_artifact.py",
        "scripts/runpod_ssh_health.sh",
        "native-kernels/orbitquant-packed-matmul/benchmarks/benchmark.py",
        "native-kernels/orbitquant-packed-matmul/tests/test_packed_matmul.py",
        "native-kernels/orbitquant-packed-matmul/torch-ext/torch_binding.cpp",
        "native-kernels/orbitquant-packed-matmul/torch-ext/torch_binding.h",
        "native-kernels/orbitquant-packed-matmul/orbitquant_packed_matmul_cuda/packed_matmul.cu",
        "native-kernels/orbitquant-packed-matmul/orbitquant_packed_matmul_metal/packed_matmul.metal",
    }
    assert required_source_paths <= tracked_strings

    forbidden_parts = {"build", ".venv", "__pycache__"}
    forbidden_suffixes = {".pyc", ".so"}
    forbidden_roots = {"artifacts", "reports", ".local-artifacts"}
    violations = [
        path.as_posix()
        for path in tracked
        if forbidden_parts.intersection(path.parts)
        or path.suffix in forbidden_suffixes
        or (path.parts and path.parts[0] in forbidden_roots)
    ]

    assert violations == []


def _built_wheel(monkeypatch, output: Path, libraries: Path | None) -> Path:
    if libraries is None:
        monkeypatch.delenv("ORBITQUANT_WHEEL_LIBRARIES", raising=False)
    else:
        monkeypatch.setenv("ORBITQUANT_WHEEL_LIBRARIES", str(libraries))
        monkeypatch.setenv("ORBITQUANT_WHEEL_PLATFORM", "manylinux_2_28_x86_64")
    builder = pytest.importorskip("hatchling.builders.wheel").WheelBuilder(str(Path.cwd()))
    return Path(next(builder.build(directory=str(output), versions=["standard"])))


def test_pure_wheel_carries_the_sources_of_the_native_kernels(monkeypatch, tmp_path) -> None:
    wheel = _built_wheel(monkeypatch, tmp_path, None)

    assert wheel.name.endswith("-py3-none-any.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    root = "orbitquant/_kernel_src"
    assert f"{root}/CMakeLists.txt" in names
    assert f"{root}/torch-ext/torch_stable_cuda.h" in names
    assert f"{root}/orbitquant_packed_matmul_metal/packed_matmul.metal" in names
    assert f"{root}/orbitquant_stq/include/orbitquant/stq_kernels.cuh" in names
    assert not any(name.startswith("orbitquant/_native/") for name in names)


def test_platform_wheel_carries_the_libraries_for_every_python(monkeypatch, tmp_path) -> None:
    libraries = tmp_path / "libraries"
    libraries.mkdir()
    for name in ("orbitquant_cpu.so", "orbitquant_cuda.so", "notes.txt"):
        (libraries / name).write_bytes(b"x")
    wheel = _built_wheel(monkeypatch, tmp_path / "out", libraries)

    assert wheel.name.endswith("-py3-none-manylinux_2_28_x86_64.whl")
    archive = zipfile.ZipFile(wheel)
    bundled = {name for name in archive.namelist() if name.startswith("orbitquant/_native/")}
    assert bundled == {
        "orbitquant/_native/orbitquant_cpu.so",
        "orbitquant/_native/orbitquant_cuda.so",
    }
    metadata = next(name for name in archive.namelist() if name.endswith(".dist-info/WHEEL"))
    assert b"Root-Is-Purelib: false" in archive.read(metadata)


def test_empty_library_directory_does_not_make_a_wheel(monkeypatch, tmp_path) -> None:
    with pytest.raises(RuntimeError, match="no native libraries"):
        _built_wheel(monkeypatch, tmp_path / "out", tmp_path)
