import sys
from types import SimpleNamespace

import pytest
import torch

import orbitquant.kernels.native_packed_matmul as native_module
from orbitquant.codebooks import get_codebook


def _install(monkeypatch, package):
    """The package is all this process has: no bundled library, no Metal."""
    monkeypatch.setattr(native_module, "_KERNELS", {})
    monkeypatch.setattr(native_module.native_ops, "supports_device", lambda device_type: False)
    monkeypatch.setitem(sys.modules, "orbitquant_packed_matmul", package)


def test_native_packed_matmul_rejects_variant_without_cpu_backend(monkeypatch):
    codebook = get_codebook(dim=16, bits=4)
    fake_kernel = SimpleNamespace(
        matmul_packed_weight=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported CPU variant must not be invoked")
        ),
        supports_device=lambda device_type: device_type == "mps",
    )
    _install(monkeypatch, fake_kernel)

    with pytest.raises(RuntimeError, match="no native CPU kernels here"):
        native_module.matmul_packed_weight_with_native_kernel(
            torch.randn(2, 16),
            torch.empty(56, dtype=torch.uint8),
            torch.ones(7, dtype=torch.bfloat16),
            codebook,
            bits=4,
            out_features=7,
            in_features=16,
        )


def test_native_device_capability_treats_legacy_variants_as_accelerator_only(monkeypatch):
    fake_legacy_kernel = SimpleNamespace(matmul_packed_weight=lambda *args, **kwargs: None)
    _install(monkeypatch, fake_legacy_kernel)

    assert native_module.native_packed_matmul_device_available("cpu") is False
    assert native_module.native_packed_matmul_device_available("mps") is True


def test_native_cpu_adaln_availability_requires_capability_operation(monkeypatch):
    fake_kernel = SimpleNamespace(
        supports_device=lambda device_type: device_type == "cpu",
        supports_cpu_adaln=lambda: True,
        matmul_packed_adaln_int4_cpu=lambda *args, **kwargs: None,
    )
    _install(monkeypatch, fake_kernel)

    assert native_module.native_cpu_adaln_available() is True


def test_native_cpu_adaln_bridge_rejects_legacy_variant(monkeypatch):
    fake_kernel = SimpleNamespace(
        supports_device=lambda device_type: device_type == "cpu",
        matmul_packed_adaln_int4_cpu=lambda *args, **kwargs: None,
    )
    _install(monkeypatch, fake_kernel)

    with pytest.raises(RuntimeError, match="does not provide the CPU AdaLN"):
        native_module.matmul_packed_adaln_int4_with_native_cpu_kernel(
            torch.randn(2, 8, dtype=torch.bfloat16),
            torch.empty(32, dtype=torch.uint8),
            torch.ones(4, 1, dtype=torch.bfloat16),
            out_features=4,
            in_features=8,
            group_size=8,
        )


def test_native_packed_w4_activation_rejects_cpu_before_loading_kernel():
    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        native_module.quantize_activations_packed_w4_with_native_kernel(
            torch.randn(2, 512),
            torch.arange(512),
            torch.ones(512, dtype=torch.int8),
            torch.linspace(-1.0, 1.0, 15),
            eps=1e-12,
            inv_sqrt_block=512**-0.5,
        )


def test_native_packed_w4_activation_availability_checks_operation(monkeypatch):
    fake_kernel = SimpleNamespace(quantize_activations_packed_w4=lambda *args, **kwargs: None)
    _install(monkeypatch, fake_kernel)

    assert native_module.native_packed_w4_activation_available()


def test_native_int8_activation_rejects_cpu_before_loading_kernel():
    with pytest.raises(RuntimeError, match="requires CUDA tensors"):
        native_module.quantize_activations_int8_with_native_kernel(
            torch.randn(2, 512),
            torch.arange(512),
            torch.ones(512, dtype=torch.int8),
            torch.linspace(-1.0, 1.0, 15),
            torch.arange(-8, 8, dtype=torch.int8),
            eps=1e-12,
            inv_sqrt_block=512**-0.5,
        )


def test_native_int8_activation_availability_checks_operation(monkeypatch):
    fake_kernel = SimpleNamespace(quantize_activations_int8=lambda *args, **kwargs: None)
    _install(monkeypatch, fake_kernel)

    assert native_module.native_int8_activation_available()


def _only_device(monkeypatch, *devices):
    monkeypatch.setattr(native_module, "_KERNELS", {})
    monkeypatch.setattr(
        native_module.native_ops, "supports_device", lambda device_type: device_type in devices
    )


def test_loader_uses_the_bundled_libraries_before_the_old_package(monkeypatch):
    old_package = SimpleNamespace(supports_device=lambda device_type: device_type == "cpu")
    monkeypatch.setitem(sys.modules, "orbitquant_packed_matmul", old_package)
    _only_device(monkeypatch, "cpu")

    assert native_module.load_native_packed_matmul_kernel("cpu") is native_module.native_ops
    # The CPU library alone must not promise the CUDA kernels.
    assert native_module.native_packed_matmul_device_available("cuda") is False
    assert native_module.native_packed_w4a4_available() is False
    assert native_module.native_packed_w4_activation_available() is False
    assert native_module.native_int8_activation_available() is False


def test_old_package_serves_the_devices_without_bundled_kernels(monkeypatch):
    old_package = SimpleNamespace(supports_device=lambda device_type: device_type == "cpu")
    monkeypatch.setitem(sys.modules, "orbitquant_packed_matmul", old_package)
    _only_device(monkeypatch, "mps")

    assert native_module.load_native_packed_matmul_kernel("mps") is native_module.native_ops
    assert native_module.load_native_packed_matmul_kernel("cpu") is old_package
    assert native_module.native_packed_matmul_device_available("cuda") is False


def test_cpu_kernels_do_not_depend_on_the_state_of_cuda(monkeypatch):
    def broken_driver():
        raise RuntimeError("CUDA must not be initialized for work on the CPU")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", broken_driver)
    monkeypatch.setattr(native_module, "_KERNELS", {})
    monkeypatch.setattr(native_module.native_ops, "_library_ops", lambda backend: SimpleNamespace())
    native_module.native_ops.supports_device.cache_clear()
    try:
        assert native_module.native_packed_matmul_device_available("cpu") is True
        assert native_module.native_stq_available() is True
    finally:
        native_module.native_ops.supports_device.cache_clear()


def test_loader_explains_why_nothing_is_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "orbitquant_packed_matmul", None)
    monkeypatch.setattr(native_module.provision, "library_detail", lambda name: f"no {name} here")
    _only_device(monkeypatch)

    with pytest.raises(RuntimeError, match="no cpu here") as exc_info:
        native_module.load_native_packed_matmul_kernel("cpu")

    assert "no cuda here" in str(exc_info.value)
    assert "dequant_bf16" in str(exc_info.value)
