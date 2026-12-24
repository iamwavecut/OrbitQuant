from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from orbitquant.cli.main import main
from orbitquant.kernels import native_ops, provision


@pytest.fixture(autouse=True)
def isolated_lookup(monkeypatch, tmp_path):
    """No library of this machine takes part in the lookup."""
    monkeypatch.delenv("ORBITQUANT_NATIVE_DIR", raising=False)
    monkeypatch.setenv("ORBITQUANT_KERNELS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(provision, "__file__", str(tmp_path / "site/orbitquant/kernels/x.py"))
    monkeypatch.setattr(provision, "_LOAD_ERRORS", {})
    monkeypatch.setattr(provision, "_source_digest", lambda: "digest")
    monkeypatch.setattr(torch, "__version__", "2.16.0")
    native_ops._library_ops.cache_clear()
    yield
    native_ops._library_ops.cache_clear()


def _library(directory: Path, backend: str = "cpu") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / provision._library_name(backend)
    path.write_bytes(b"not a library")
    return path


@pytest.mark.parametrize(
    "system,name",
    [
        ("linux", "orbitquant_cuda.so"),
        ("darwin", "orbitquant_cuda.dylib"),
        ("win32", "orbitquant_cuda.dll"),
    ],
)
def test_library_name_follows_the_platform(monkeypatch, system, name):
    monkeypatch.setattr(sys, "platform", system)
    assert provision._library_name("cuda") == name


def test_lookup_prefers_the_override_then_the_wheel_then_the_cache(monkeypatch, tmp_path):
    assert provision.find_library("cpu") is None
    cached = _library(tmp_path / "cache/native/digest")
    assert provision.find_library("cpu") == cached
    bundled = _library(tmp_path / "site/orbitquant/_native")
    assert provision.find_library("cpu") == bundled
    override = _library(tmp_path / "override")
    monkeypatch.setenv("ORBITQUANT_NATIVE_DIR", str(override.parent))
    assert provision.find_library("cpu") == override
    # A directory without this backend does not hide the next one.
    assert provision.find_library("cuda") is None


def test_cache_of_other_sources_is_not_used(tmp_path):
    _library(tmp_path / "cache/native/other")
    assert provision.find_library("cpu") is None


@pytest.mark.parametrize("version,found", [("2.9.1+cu128", False), ("2.10.0", True)])
def test_library_needs_the_stable_abi_of_torch(monkeypatch, tmp_path, version, found):
    _library(tmp_path / "site/orbitquant/_native")
    monkeypatch.setattr(torch, "__version__", version)
    assert (provision.find_library("cpu") is not None) is found
    if not found:
        assert "needs torch>=2.10" in provision.library_detail("cpu")


def test_cuda_library_is_not_loaded_into_a_cpu_build_of_torch(monkeypatch, tmp_path):
    _library(tmp_path / "site/orbitquant/_native", "cuda")
    monkeypatch.setattr(torch.version, "cuda", None)
    assert native_ops._library_ops("cuda") is None
    assert "built without CUDA" in provision.library_detail("cuda")


def test_broken_library_is_reported(tmp_path):
    library = _library(tmp_path / "site/orbitquant/_native")
    assert native_ops._library_ops("cpu") is None
    assert f"{library} failed to load" in provision.library_detail("cpu")


def test_load_error_names_the_reason_of_the_system_loader(monkeypatch, tmp_path):
    _library(tmp_path / "site/orbitquant/_native")

    def fail(path):
        raise OSError(f"Could not load this library: {path}") from OSError("missing cudart.dll")

    monkeypatch.setattr(torch.ops, "load_library", fail)
    assert native_ops._library_ops("cpu") is None
    assert "missing cudart.dll" in provision.library_detail("cpu")


def test_missing_library_names_both_remedies():
    detail = provision.library_detail("cpu")
    assert "platform wheel" in detail
    assert "orbitquant kernels-install" in detail


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown native backend"):
        provision.find_library("metal")


def test_build_compiles_into_the_cache(monkeypatch, tmp_path):
    commands = []

    def fake_run(command):
        commands.append(command)
        if "--install" in command:
            _library(Path(command[command.index("--prefix") + 1]))

    monkeypatch.setattr(provision, "kernel_source_root", lambda: tmp_path / "sources")
    monkeypatch.setattr(provision.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(provision, "_run", fake_run)
    directory = provision.build_libraries(cuda=False)
    assert provision.find_library("cpu") == directory / provision._library_name("cpu")
    assert [path.name for path in directory.iterdir()] == [provision._library_name("cpu")]
    assert "-DORBITQUANT_CUDA=OFF" in commands[0]


def test_build_needs_cmake(monkeypatch, tmp_path):
    monkeypatch.setattr(provision, "kernel_source_root", lambda: tmp_path)
    monkeypatch.setattr(provision.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="CMake is required"):
        provision.build_libraries()


def test_build_does_not_skip_cuda_silently(monkeypatch, tmp_path):
    monkeypatch.setattr(provision, "kernel_source_root", lambda: tmp_path)
    monkeypatch.setattr(
        provision.shutil, "which", lambda name: None if name == "nvcc" else f"/bin/{name}"
    )
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    with pytest.raises(RuntimeError, match="--cpu-only"):
        provision.build_libraries()


def test_failed_build_shows_the_compiler_output():
    with pytest.raises(RuntimeError, match="the reason"):
        provision._run([sys.executable, "-c", "import sys; sys.exit('the reason')"])


def test_cli_reports_status_and_build_failure(monkeypatch, capsys):
    assert main(["kernels-status"]) == 0
    assert '"torch_minimum": "2.10"' in capsys.readouterr().out

    def fail(**kwargs):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(provision, "build_libraries", fail)
    assert main(["kernels-install"]) == 1
    assert "no compiler" in capsys.readouterr().err
