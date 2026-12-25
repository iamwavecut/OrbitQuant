from __future__ import annotations

import re
from pathlib import Path

import pytest

KERNEL_ROOT = Path("native-kernels/orbitquant-packed-matmul")
NATIVE_OPS = Path("src/orbitquant/kernels/native_ops.py")


def _operator_names(source: str, library: str) -> set[str]:
    block = re.search(rf"STABLE_TORCH_LIBRARY\({library}, ops\) \{{(.*?)\n\}}", source, re.DOTALL)
    assert block is not None
    return set(re.findall(r'ops\.def\(\s*"(\w+)\(', block.group(1)))


def test_native_sources_stay_on_the_stable_abi_of_torch() -> None:
    # One unstable header would tie the libraries to a single PyTorch release again.
    unstable = re.compile(
        r"#include\s*[<\"](ATen|c10|torch/(?!csrc/stable/|csrc/inductor/aoti_torch/c/|headeronly/))"
        r"|\b(at|c10::cuda)::|\btorch::(?!stable|headeronly)\w|pybind11|Python\.h"
    )
    sources = [
        path
        for directory in (
            "torch-ext",
            "orbitquant_packed_matmul_cpu",
            "orbitquant_packed_matmul_cuda",
        )
        for path in (KERNEL_ROOT / directory).iterdir()
    ]
    assert len(sources) > 15
    violations = [
        f"{path}: {match.group(0)}"
        for path in sources
        if (match := unstable.search(path.read_text(encoding="utf-8")))
    ]
    assert not violations


def test_python_calls_match_the_registered_operators() -> None:
    binding = (KERNEL_ROOT / "torch-ext/torch_binding.cpp").read_text(encoding="utf-8")
    calls = NATIVE_OPS.read_text(encoding="utf-8")
    for backend in ("cpu", "cuda"):
        registered = _operator_names(binding, f"orbitquant_{backend}")
        implemented = set(
            re.findall(
                r'ops\.impl\(\s*"(\w+)"',
                binding.split(f"STABLE_TORCH_LIBRARY_IMPL(orbitquant_{backend}")[1].split("\n}")[0],
            )
        )
        used = set(re.findall(rf'_ops\("{backend}"\)\.(\w+)\(', calls))
        assert registered == implemented
        assert registered == used | {"matmul_packed_weight"}


def test_library_build_supports_every_torch_from_the_minimum() -> None:
    from orbitquant.kernels.provision import TORCH_MINIMUM

    build = (KERNEL_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    minimum = ".".join(map(str, TORCH_MINIMUM))
    assert f'set(ORBITQUANT_TORCH_TARGET "{minimum}"' in build
    assert "CMAKE_CUDA_RUNTIME_LIBRARY Static" in build
    # A private C++ runtime breaks exceptions that cross into PyTorch.
    assert "-static-libstdc++" not in build


def test_kernel_sources_expose_the_current_runtime_contract() -> None:
    public_api = NATIVE_OPS.read_text(encoding="utf-8")
    cuda_source = (KERNEL_ROOT / "orbitquant_packed_matmul_cuda/packed_matmul.cu").read_text(
        encoding="utf-8"
    )
    metal_source = (KERNEL_ROOT / "orbitquant_packed_matmul_metal/packed_matmul.metal").read_text(
        encoding="utf-8"
    )
    cpu_source = (KERNEL_ROOT / "orbitquant_packed_matmul_cpu/packed_matmul_cpu.cpp").read_text(
        encoding="utf-8"
    )
    cpu_isa_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/cpu_isa.cpp"
    ).read_text(encoding="utf-8")
    cpu_msvc_avx2_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/cpu_msvc_avx2.cpp"
    ).read_text(encoding="utf-8")
    cpu_threads_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/cpu_threads.cpp"
    ).read_text(encoding="utf-8")
    cpu_neon_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/packed_matmul_neon.cpp"
    ).read_text(encoding="utf-8")
    cpu_avx2_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/packed_matmul_x86.cpp"
    ).read_text(encoding="utf-8")
    cpu_avx512_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/packed_matmul_x86_avx512.cpp"
    ).read_text(encoding="utf-8")
    cpu_activation_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/quantize_activations_cpu.cpp"
    ).read_text(encoding="utf-8")
    cpu_adaln_source = (
        KERNEL_ROOT / "orbitquant_packed_matmul_cpu/packed_adaln_cpu.cpp"
    ).read_text(encoding="utf-8")

    for token in (
        "packed_weight_indices",
        "row_norms",
        "centroids",
        "bits",
        "out_features",
        "in_features",
        "block_m",
        "block_n",
        "block_k",
    ):
        assert token in public_api
    assert re.search(r"byte_index\s*=\s*bit_start\s*>>\s*3", cuda_source)
    assert re.search(r"bit_offset\s*=\s*bit_start\s*&\s*7", cuda_source)
    assert "packed_weight_indices.scalar_type() == ScalarType::Byte" in cuda_source
    assert "row_norms.scalar_type() == ScalarType::BFloat16" in cuda_source
    assert "centroids.scalar_type() == ScalarType::Float" in cuda_source
    assert "bias.scalar_type() == x.scalar_type()" in cuda_source
    assert 'auxiliary_dtype = torch.bfloat16 if x.device.type == "cuda"' in public_api
    assert "packed_matmul_forward_float" in metal_source
    assert "packed_matmul_forward_half" in metal_source
    assert "packed_matmul_forward_bfloat16" in metal_source
    assert "packed_matmul_padded_mma_value<bfloat" in metal_source
    assert "scalar_t(acc)" in metal_source
    assert "threadgroup float shared[" in metal_source
    assert "math_mode(fast)" in metal_source
    assert "threadgroup_barrier(mem_flags::mem_threadgroup)" in metal_source
    assert "params.block_k" in metal_source
    assert "torch::headeronly::ScalarType" in cpu_source
    assert "packed_matmul_neon_available" in cpu_source
    assert "vfmaq_f32" in cpu_neon_source
    assert "packed_matmul_scalar_range" in cpu_neon_source
    assert "ORBITQUANT_CPU_ISA" in cpu_source
    assert "packed_matmul_x86_avx2_available" in cpu_source
    assert "_mm256_permutevar8x32_ps" in cpu_avx2_source
    assert "runtime_has_avx2_fma_f16c" in cpu_isa_source
    assert "__cpuidex" in cpu_isa_source
    assert "activation_fwht_msvc_avx2" in cpu_msvc_avx2_source
    assert "packed_adaln_msvc_avx2_range" in cpu_msvc_avx2_source
    assert "_mm512_permutexvar_ps" in cpu_avx512_source
    assert "_mm512_permutexvar_epi16" in cpu_avx512_source
    assert "_mm512_dpbf16_ps" in cpu_avx512_source
    assert '__builtin_cpu_supports("avx512bf16")' in cpu_avx512_source
    assert "kPrimaryRowTile = 8" in cpu_avx512_source
    assert "quantize_lookup_avx2" in cpu_activation_source
    assert "quantize_lookup_avx512" in cpu_activation_source
    assert "_mm512_mask_add_epi32" in cpu_activation_source
    assert "select_activation_isa" in cpu_activation_source
    assert "packed_adaln_scalar_range" in cpu_adaln_source
    assert "packed_adaln_neon_range" in cpu_adaln_source
    assert "packed_adaln_avx2_range" in cpu_adaln_source
    assert "packed_adaln_avx512_range" in cpu_adaln_source
    assert "_mm512_dpbf16_ps" in cpu_adaln_source
    assert "sched_getaffinity" in cpu_threads_source
    assert "physical_package_id" in cpu_threads_source
    assert "hw.perflevel0.physicalcpu" in cpu_threads_source


@pytest.mark.parametrize("name", ["stq_tile.cuh", "rpbh_cells.cuh"])
def test_device_headers_define_no_kernel(name: str) -> None:
    """A program may include them in several .cu files, and a kernel would then be defined twice."""
    headers = KERNEL_ROOT / "orbitquant_stq/include/orbitquant"
    assert "__global__" not in (headers / name).read_text(encoding="utf-8")


def test_cuda_kernel_uses_wmma_for_supported_bf16_and_fp16_low_bit_modes() -> None:
    cuda_source = (KERNEL_ROOT / "orbitquant_packed_matmul_cuda/packed_matmul.cu").read_text(
        encoding="utf-8"
    )

    assert "orbitquant_packed_matmul_wmma_bf16_kernel" in cuda_source
    assert "orbitquant_packed_matmul_wmma_half_kernel" in cuda_source
    assert "wmma::mma_sync" in cuda_source
    for bits in (2, 3, 4, 6, 8):
        assert f"ORBITQUANT_LAUNCH_BF16({bits});" in cuda_source
        assert f"ORBITQUANT_LAUNCH_HALF({bits});" in cuda_source


def test_kernel_benchmark_reports_reference_comparison() -> None:
    benchmark_source = (KERNEL_ROOT / "benchmarks/benchmark.py").read_text(encoding="utf-8")

    assert "torch.nn.functional.linear" in benchmark_source
    assert "reference_weight" in benchmark_source
    assert "materialize_reference_weight" in benchmark_source
    assert "packed_seconds_per_iter" in benchmark_source
    assert 'choices=["cpu", "cuda", "mps"]' in benchmark_source
    assert "packed_first_call_seconds" in benchmark_source
    assert "packed_hot_median_seconds" in benchmark_source
    assert "packed_hot_p95_seconds" in benchmark_source
    assert "predequantized_f_linear_seconds_per_iter" in benchmark_source
    assert "predequantized_hot_median_seconds" in benchmark_source
    assert "predequantized_hot_p95_seconds" in benchmark_source
    assert "dequantize_then_f_linear_seconds_per_iter" in benchmark_source
    assert "dequantize_then_hot_median_seconds" in benchmark_source
    assert "dequantize_then_hot_p95_seconds" in benchmark_source
    assert "packed_weight_indices_bytes" in benchmark_source
    assert "row_norms_bytes" in benchmark_source
    assert "centroid_bytes" in benchmark_source
    assert "packed_weight_path_bytes" in benchmark_source
    assert "materialized_weight_bytes" in benchmark_source
    assert "packed_weight_path_vs_materialized_weight_ratio" in benchmark_source
    assert "packed_vs_predequantized_f_linear_speedup" in benchmark_source
    assert "packed_vs_dequantize_then_f_linear_speedup" in benchmark_source
    assert "reference_seconds_per_iter" in benchmark_source
    assert "packed_vs_reference_speedup" in benchmark_source
    assert "max_abs_error" in benchmark_source
    assert "relative_rmse" in benchmark_source
