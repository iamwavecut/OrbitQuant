import hashlib
import importlib.util
import os
import subprocess
import tomllib
from pathlib import Path

import orbitquant


def test_github_actions_cpu_unit_workflow_exists():
    workflow = Path(".github/workflows/ci.yml")

    assert workflow.is_file()
    text = workflow.read_text(encoding="utf-8")
    assert "uses: actions/checkout@v7" in text
    assert "uses: actions/setup-python@v6" in text
    assert "uses: astral-sh/setup-uv@v8.3.0" in text
    assert "uv sync --extra dev --extra hf --extra eval" in text
    assert "uv run ruff check ." in text
    assert "HF integration tests" in text
    assert "scripts/run_hf_compat_checks.sh --mode current" in text
    assert "uv run pytest" in text
    assert "uv run --with build python -m build" in text
    assert "uv run --with twine python -m twine check dist/*" in text
    assert "uv pip install --python" in text
    assert "dist/*.whl" in text
    assert "orbitquant-0.1.0-py3-none-any.whl" not in text
    assert "orbitquant --version" in text
    assert "uses: ./.github/workflows/wheels.yml" in text


def test_wheels_workflow_builds_and_tests_every_platform():
    text = Path(".github/workflows/wheels.yml").read_text(encoding="utf-8")

    assert "workflow_call:" in text
    assert "scripts/build_linux_wheel.sh" in text
    for artifact in ("pure", "linux-${{ matrix.arch }}", "macos-arm64", "windows-x86_64"):
        assert f"name: distribution-{artifact}" in text
    # Each wheel must work with the oldest supported and the newest PyTorch.
    assert 'torch: ["==2.10.0", ""]' in text
    assert 'test_installed_wheel.sh "${{ matrix.torch }}" "${{ matrix.index }}"' in text
    macos = text[text.index("  macos:") : text.index("  windows:")]
    assert 'test_installed_wheel.sh "==2.10.0"\n' in macos
    assert "test_installed_wheel.sh\n" in macos
    linux = Path("scripts/build_linux_wheel.sh")
    assert "auditwheel repair" in linux.read_text(encoding="utf-8")
    installed = Path("scripts/test_installed_wheel.sh")
    assert "check_installed_wheel.py" in installed.read_text(encoding="utf-8")
    assert all(os.access(script, os.X_OK) for script in (linux, installed))


def test_package_version_matches_import_version():
    with Path("pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    assert project["version"] == orbitquant.__version__


def test_github_actions_pypi_publish_workflow_uses_trusted_publishing():
    workflow = Path(".github/workflows/publish-pypi.yml")

    assert workflow.is_file()
    text = workflow.read_text(encoding="utf-8")
    assert "workflow_dispatch" in text
    assert "version:" in text
    assert "test \"$version\" = \"${{ inputs.version }}\"" in text
    # It uploads the files that the CI run of the same commit built and tested.
    assert '--workflow ci.yml --branch main --event push --commit "$GITHUB_SHA"' in text
    assert "--status success" in text
    assert "run-id: ${{ steps.ci.outputs.run }}" in text
    assert "wheels.yml" not in text
    assert "uses: actions/download-artifact@v8" in text
    assert "environment:" in text
    assert "name: pypi" in text
    assert "id-token: write" in text
    assert "uses: pypa/gh-action-pypi-publish@release/v1" in text
    assert "TWINE_PASSWORD" not in text
    assert "PYPI_API_TOKEN" not in text
    assert 'scripts/check_release_files.py "${{ inputs.version }}" dist' in text


def test_pypi_gets_the_pure_wheel_after_the_platform_wheels():
    text = Path(".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")
    platforms, pure = text.split("\n  platform-wheels:\n")[1].split("\n  pure-wheel:\n")
    assert 'pattern: "distribution-{linux,macos,windows}-*"' in platforms
    assert "needs: [check, platform-wheels]" in pure
    assert "pattern: distribution-pure" in pure


def test_a_release_continues_only_with_the_files_it_began_with(tmp_path):
    path = Path("scripts/check_release_files.py")
    spec = importlib.util.spec_from_file_location("check_release_files", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("a.whl", "b.tar.gz"):
        (tmp_path / name).write_bytes(name.encode())
    ours = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("a.whl", "b.tar.gz")}
    assert module.foreign_files(tmp_path, {}) == []
    assert module.foreign_files(tmp_path, {"a.whl": ours["a.whl"]}) == []
    other = {"a.whl": ours["b.tar.gz"], "b.tar.gz": ours["b.tar.gz"], "c.whl": ours["a.whl"]}
    assert module.foreign_files(tmp_path, other) == ["a.whl", "c.whl"]


def test_kernel_check_scripts_are_executable_and_stage_logged():
    for script_name in ("run_cuda_kernel_checks.sh", "run_mps_kernel_checks.sh"):
        script = Path("scripts") / script_name
        assert script.is_file()
        assert os.access(script, os.X_OK)

        text = script.read_text(encoding="utf-8")
        assert "REMOTE_STAGE" in text
        assert "orbitquant kernel-info" in text
        assert "activation_norm_rpbh_quant_rescale" in text
        assert "packed_weight_matmul" in text
        assert "--runtime-mode native_packed_matmul" in text
        assert text.index("kernel-tests-start") < text.index("native-packed-matmul-bench-start")
        assert "| require_native_runtime" in text

    cuda_script = Path("scripts/run_cuda_kernel_checks.sh").read_text(encoding="utf-8")
    assert "triton-cuda-kernel-contract-ok" in cuda_script
    assert "triton>=3.5" in cuda_script
    assert "orbitquant kernels-install" in cuda_script
    assert "native-cuda-library-ok" in cuda_script
    assert 'pytest "$NATIVE_KERNEL_SOURCE_DIR/tests" -q' in cuda_script
    # The layer tests skip the native paths when the library is not there yet.
    assert cuda_script.index("native-library-done") < cuda_script.index("kernel-tests-start")

    mps_script = Path("scripts/run_mps_kernel_checks.sh").read_text(encoding="utf-8")
    assert "MPS Metal compile_shader is not available" in mps_script
    assert "mps-kernel-contract-ok" in mps_script
    assert "--dtype bfloat16" in mps_script
    assert "upstream_native_mps_op" in mps_script


def test_runpod_ssh_health_script_uses_sterile_ssh_probe():
    script = Path("scripts/runpod_ssh_health.sh")

    assert script.is_file()
    assert os.access(script, os.X_OK)

    text = script.read_text(encoding="utf-8")
    assert "It does not\nquery, create, stop, or modify pods." in text
    assert "-F /dev/null" in text
    assert "-tt" in text
    assert "-o IdentitiesOnly=yes" in text
    assert "-o ControlMaster=no" in text
    assert "-o ControlPath=none" in text
    assert "-o PreferredAuthentications=publickey" in text
    assert "-o PasswordAuthentication=no" in text
    assert "-o KbdInteractiveAuthentication=no" in text
    assert "__RUNPOD_SSH_HEALTH_OK__" in text
    assert "RUNPOD_SSH_HEALTH_READY" in text
    assert "feeds the health command through stdin" in text
    assert "runpodctl pod" not in text


def test_runpod_ssh_health_script_executes_clean_probe_with_web_ui_command(tmp_path):
    fake_ssh = tmp_path / "ssh"
    fake_ssh.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$@\" > \"$RUNPOD_FAKE_SSH_ARGS\"\n"
        "cat > \"$RUNPOD_FAKE_SSH_STDIN\"\n"
        "printf '__RUNPOD_SSH_HEALTH_OK__\\nfake-host\\n'\n",
        encoding="utf-8",
    )
    fake_ssh.chmod(0o755)
    key_path = tmp_path / "id_ed25519"
    key_path.write_text("fake-key", encoding="utf-8")
    args_path = tmp_path / "ssh-args.txt"
    stdin_path = tmp_path / "ssh-stdin.txt"
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    env["RUNPOD_FAKE_SSH_ARGS"] = str(args_path)
    env["RUNPOD_FAKE_SSH_STDIN"] = str(stdin_path)

    result = subprocess.run(
        [
            "scripts/runpod_ssh_health.sh",
            "ssh",
            "pod-user@ssh.runpod.io",
            "-i",
            str(key_path),
            "-p",
            "45678",
        ],
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )

    ssh_args = args_path.read_text(encoding="utf-8").splitlines()
    ssh_stdin = stdin_path.read_text(encoding="utf-8")
    assert "RUNPOD_SSH_HEALTH_READY target=pod-user@ssh.runpod.io" in result.stdout
    assert ssh_args[:3] == ["-F", "/dev/null", "-tt"]
    assert "-o" in ssh_args
    assert "IdentitiesOnly=yes" in ssh_args
    assert "ControlMaster=no" in ssh_args
    assert "ControlPath=none" in ssh_args
    assert "PreferredAuthentications=publickey" in ssh_args
    assert "-i" in ssh_args
    assert str(key_path) in ssh_args
    assert "-p" in ssh_args
    assert "45678" in ssh_args
    assert "pod-user@ssh.runpod.io" in ssh_args
    assert not any("__RUNPOD_SSH_HEALTH_OK__" in arg for arg in ssh_args)
    assert "__RUNPOD_SSH_HEALTH_OK__" in ssh_stdin
    assert ssh_stdin.rstrip().endswith("exit")


def test_runpod_ssh_health_script_accepts_runpod_pty_control_sequences(tmp_path):
    fake_ssh = tmp_path / "ssh"
    fake_ssh.write_text(
        "#!/usr/bin/env bash\n"
        "cat > /dev/null\n"
        "printf '\\033[?2004l__RUNPOD_SSH_HEALTH_OK__\\nfake-host\\n'\n",
        encoding="utf-8",
    )
    fake_ssh.chmod(0o755)
    key_path = tmp_path / "id_ed25519"
    key_path.write_text("fake-key", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [
            "scripts/runpod_ssh_health.sh",
            "pod-user@ssh.runpod.io",
            str(key_path),
        ],
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )

    assert "RUNPOD_SSH_HEALTH_READY target=pod-user@ssh.runpod.io" in result.stdout


def test_native_kernels_have_no_package_of_their_own():
    package_root = Path("native-kernels/orbitquant-packed-matmul")

    assert not (package_root / "setup.py").exists()
    assert not (package_root / "pyproject.toml").exists()

    cuda_source = (
        package_root / "orbitquant_packed_matmul_cuda/packed_matmul.cu"
    ).read_text(encoding="utf-8")
    assert cuda_source.count("STD_CUDA_KERNEL_LAUNCH_CHECK();") == 13
    assert "orbitquant_packed_matmul_small_rows_kernel" in cuda_source
    assert "w4::quantize_kernel" in cuda_source
    assert "orbitquant_quantize_rows_int8_kernel" in cuda_source
    assert "orbitquant_int8_rows_gemv_kernel" in cuda_source


def test_hf_compatibility_script_is_executable_and_release_dev_aware():
    script = Path("scripts/run_hf_compat_checks.sh")

    assert script.is_file()
    assert os.access(script, os.X_OK)

    text = script.read_text(encoding="utf-8")
    assert "HF_COMPAT_STAGE" in text
    assert "--mode current|release|dev|all" in text
    assert "git+https://github.com/huggingface/diffusers.git" in text
    assert "git+https://github.com/huggingface/transformers.git" in text
    assert "build_diffusers_pipeline_quantization_config" in text
    assert "tests/test_quantizer_adapter.py" in text
    assert "tests/test_pipeline_helpers.py" in text
    assert "tests/test_diffusers_modelmixin_integration.py" in text
    assert "tests/test_transformers_pretrained_integration.py" in text


def test_paper_methodology_script_is_executable_and_scope_limited():
    script = Path("scripts/run_paper_methodology_checks.sh")

    assert script.is_file()
    assert os.access(script, os.X_OK)

    text = script.read_text(encoding="utf-8")
    assert "PAPER_METHOD_STAGE" in text
    assert "tests/test_codebooks.py" in text
    assert "tests/test_rpbh.py" in text
    assert "tests/test_orbit_linear.py" in text
    assert "tests/test_adaln_rtn.py" in text
    assert "tests/test_paper_reference_oracle.py" in text
    assert "tests/test_target_policies.py" in text
    assert "orbitquant inspect-policy" in text
    assert "flux1-schnell-native" in text
    assert "z-image-native" in text
    assert "wan-native" in text
    assert "GenEval" in text
    assert "VBench" in text
    assert "model generation" in text


def test_pyproject_has_release_package_metadata():
    payload = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    project = payload["project"]

    assert project["license"] == "Apache-2.0"
    assert "diffusion" in project["keywords"]
    assert "quantization" in project["keywords"]
    assert "License :: OSI Approved :: Apache Software License" in project["classifiers"]
    assert "Topic :: Scientific/Engineering :: Artificial Intelligence" in (
        project["classifiers"]
    )
    assert project["urls"]["Repository"] == "https://github.com/iamwavecut/OrbitQuant"
    assert project["urls"]["Paper"] == "https://arxiv.org/abs/2607.02461"
