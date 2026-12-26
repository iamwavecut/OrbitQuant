import json
from dataclasses import replace

import pytest

from orbitquant import recipe
from orbitquant.config import ARTIFACT_FORMAT_VERSION, OrbitQuantConfig


def test_orbit_quant_config_round_trips_to_dict():
    config = OrbitQuantConfig(
        weight_bits=3,
        activation_bits=3,
        target_policy="flux",
        activation_kernel_backend="cpu",
        modules_to_not_convert=["text_encoder"],
    )

    restored = OrbitQuantConfig.from_dict(config.to_dict())

    assert restored.weight_bits == 3
    assert restored.activation_bits == 3
    assert restored.target_policy == "flux"
    assert restored.activation_kernel_backend == "cpu"
    assert restored.modules_to_not_convert == ["text_encoder"]
    assert restored.quant_method == "orbitquant"


@pytest.mark.parametrize(("weight_quantizer", "version"), [("stq", 2), ("lloyd_max", 1)])
def test_the_weight_format_decides_the_format_version(weight_quantizer, version):
    written = OrbitQuantConfig(weight_quantizer=weight_quantizer).to_dict()
    assert written["artifact_format_version"] == version
    assert OrbitQuantConfig.from_dict(written).weight_quantizer == weight_quantizer


def test_other_widths_have_no_stq_weights():
    config = OrbitQuantConfig()
    assert config.weight_quantizer == "stq"
    assert replace(config, weight_bits=8).weight_quantizer == "lloyd_max"
    assert OrbitQuantConfig(weight_bits=8, weight_quantizer="stq").weight_quantizer == "lloyd_max"


@pytest.mark.parametrize(
    "widths",
    [
        {"weight_bits": 6},
        {"module_bits": {"p": 6}},
        {"weight_bits": 2, "lowbit_protected_bits": 6},
    ],
)
def test_six_bits_are_stq_tiles_from_format_3_on(widths):
    # OrbitQuant 0.24 and older wrote Lloyd-Max codes of 6 bits next to STQ tiles.
    config = OrbitQuantConfig(**widths)
    assert config.weight_quantizer == "stq" and config.stores_stq(6) and not config.stores_stq(8)
    written = config.to_dict()
    assert written["artifact_format_version"] == 3
    assert OrbitQuantConfig.from_dict(written).stores_stq(6)
    old = OrbitQuantConfig.from_dict(written | {"artifact_format_version": 2})
    assert old.stores_stq(4) and not old.stores_stq(6)
    assert old.to_dict()["artifact_format_version"] == 2
    assert not replace(old, activation_bits=8).stores_stq(6)


def test_a_configuration_without_an_old_artifact_takes_six_bits_as_stq():
    assert OrbitQuantConfig.from_dict({"weight_bits": 6, "weight_quantizer": "stq"}).stores_stq(6)
    # The options of a model of 4 bits, used again for a new model.
    loaded = OrbitQuantConfig.from_dict(OrbitQuantConfig(weight_bits=4).to_dict())
    assert replace(loaded, module_bits={"p": 6}).stores_stq(6)


NEWER = ARTIFACT_FORMAT_VERSION + 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"artifact_format_version": NEWER}, f"format {NEWER}"),
        ({"codebook_tables": "x"}, r"format 2, unknown options \['codebook_tables'\]"),
    ],
)
def test_a_configuration_of_a_newer_release_asks_for_an_update(change, reason):
    with pytest.raises(ValueError, match=reason + ".*pip install -U orbitquant"):
        OrbitQuantConfig.from_dict(OrbitQuantConfig().to_dict() | change)


def test_named_recipe_builds_universal_config_and_accepts_overrides():
    config = recipe("W3A3", runtime_mode="dequant_bf16")

    assert config.weight_bits == 3
    assert config.activation_bits == 3
    assert config.target_policy == "universal"
    assert config.runtime_mode == "dequant_bf16"


def test_named_recipe_rejects_unknown_profile():
    try:
        recipe("w5a5")
    except ValueError as exc:
        assert "w2a3" in str(exc)
        assert "w4a6" in str(exc)
    else:
        raise AssertionError("unknown recipe was accepted")


def test_orbit_quant_config_supports_hf_json_helpers():
    config = OrbitQuantConfig(weight_bits=3, activation_bits=3, block_size=8)

    payload = json.loads(config.to_json_string())
    restored = OrbitQuantConfig.from_dict(payload)

    assert payload["quant_method"] == "orbitquant"
    assert payload["weight_bits"] == 3
    assert payload["activation_bits"] == 3
    assert restored.weight_bits == 3
    assert restored.activation_bits == 3


def test_orbit_quant_config_default_epsilon_matches_paper_equation():
    config = OrbitQuantConfig()

    assert config.activation_eps == 1e-10


def test_orbit_quant_config_defaults_to_converged_codebook_version():
    assert OrbitQuantConfig().codebook_version == 3


def test_orbit_quant_config_reads_unversioned_artifacts_as_legacy_codebooks():
    restored = OrbitQuantConfig.from_dict({"weight_bits": 4, "activation_bits": 4})

    assert restored.codebook_version == 1


def test_orbit_quant_config_defaults_to_parent_class_policy_version():
    assert OrbitQuantConfig().target_policy_version == 2
    restored = OrbitQuantConfig.from_dict(OrbitQuantConfig().to_dict())
    assert restored.target_policy_version == 2


def test_orbit_quant_config_reads_unversioned_artifacts_as_name_token_policy():
    restored = OrbitQuantConfig.from_dict({"weight_bits": 4, "activation_bits": 4})

    assert restored.target_policy_version == 1


def test_orbit_quant_config_rejects_unknown_policy_version():
    with pytest.raises(ValueError, match="target_policy_version"):
        OrbitQuantConfig(target_policy_version=3)


def test_orbit_quant_config_defaults_to_auto_fused_runtime_mode():
    config = OrbitQuantConfig()

    assert config.runtime_mode == "auto_fused"
    assert config.packed_matmul_block_m == 64
    assert config.packed_matmul_block_n == 64
    assert config.packed_matmul_block_k == 128
    assert config.packed_matmul_num_warps == 4


def test_orbit_quant_config_defaults_to_auto_lowbit_interior_protection():
    config = OrbitQuantConfig()

    assert config.lowbit_interior_protection == "auto"


def test_orbit_quant_config_preserves_legacy_uniform_interior_from_dict():
    config = OrbitQuantConfig.from_dict({"weight_bits": 2, "activation_bits": 4})

    assert config.lowbit_interior_protection is False


def test_orbit_quant_config_rejects_invalid_lowbit_interior_protection():
    try:
        OrbitQuantConfig(lowbit_interior_protection="enabled")
    except ValueError as exc:
        assert "lowbit_interior_protection" in str(exc)
    else:
        raise AssertionError("invalid lowbit_interior_protection was accepted")


def test_orbit_quant_config_accepts_auto_fused_runtime_mode():
    config = OrbitQuantConfig(runtime_mode="auto_fused")

    assert config.runtime_mode == "auto_fused"


def test_orbit_quant_config_accepts_triton_packed_matmul_runtime_mode():
    config = OrbitQuantConfig(runtime_mode="triton_packed_matmul")

    assert config.runtime_mode == "triton_packed_matmul"


def test_orbit_quant_config_accepts_explicit_triton_rocm_activation_backend():
    config = OrbitQuantConfig(activation_kernel_backend="triton_rocm")

    assert config.activation_kernel_backend == "triton_rocm"


def test_orbit_quant_config_accepts_explicit_triton_xpu_activation_backend():
    config = OrbitQuantConfig(activation_kernel_backend="triton_xpu")

    assert config.activation_kernel_backend == "triton_xpu"


def test_orbit_quant_config_accepts_native_packed_matmul_runtime_mode():
    config = OrbitQuantConfig(runtime_mode="native_packed_matmul")

    assert config.runtime_mode == "native_packed_matmul"


def test_orbit_quant_config_round_trips_packed_matmul_tile_config():
    config = OrbitQuantConfig(
        packed_matmul_block_m=32,
        packed_matmul_block_n=64,
        packed_matmul_block_k=64,
        packed_matmul_num_warps=8,
    )

    restored = OrbitQuantConfig.from_dict(config.to_dict())

    assert restored.packed_matmul_block_m == 32
    assert restored.packed_matmul_block_n == 64
    assert restored.packed_matmul_block_k == 64
    assert restored.packed_matmul_num_warps == 8


def test_orbit_quant_config_rejects_invalid_bits():
    try:
        OrbitQuantConfig(weight_bits=2.1, activation_bits=4)
    except ValueError as exc:
        assert "weight_bits" in str(exc)
    else:
        raise AssertionError("invalid weight_bits were accepted")


def test_orbit_quant_config_rejects_invalid_activation_kernel_backend():
    try:
        OrbitQuantConfig(activation_kernel_backend="cuda")
    except ValueError as exc:
        assert "activation_kernel_backend" in str(exc)
    else:
        raise AssertionError("invalid activation_kernel_backend was accepted")


def test_orbit_quant_config_rejects_invalid_module_dtype_override():
    try:
        OrbitQuantConfig(modules_dtype_dict={"int8": ["transformer_blocks.0.attn.to_q"]})
    except ValueError as exc:
        assert "modules_dtype_dict" in str(exc)
    else:
        raise AssertionError("invalid modules_dtype_dict dtype was accepted")


def test_orbit_quant_config_rejects_unknown_target_policy():
    try:
        OrbitQuantConfig(target_policy="flxu")
    except ValueError as exc:
        assert "target_policy" in str(exc)
    else:
        raise AssertionError("unknown target_policy was accepted")


def test_orbit_quant_config_rejects_unimplemented_serialized_knobs():
    invalid_kwargs = [
        {"row_norm_dtype": "float32"},
        {"activation_norm_dtype": "bfloat16"},
        {"codebook_dtype": "bfloat16"},
        {"weight_pack_dtype": "int32"},
        {"adaln_policy": "orbitquant"},
    ]

    for kwargs in invalid_kwargs:
        try:
            OrbitQuantConfig(**kwargs)
        except ValueError as exc:
            assert next(iter(kwargs)) in str(exc)
        else:
            raise AssertionError(f"unsupported OrbitQuantConfig kwargs accepted: {kwargs}")


def test_defaults_take_the_measured_improvements_over_the_paper():
    config = OrbitQuantConfig()
    assert config.rotation_rounds == "auto"
    assert config.codebook_version == 3
    assert config.activation_quantizer == "lloyd_max"
    assert OrbitQuantConfig(activation_bits=8).activation_quantizer == "absmax_int8"
    assert OrbitQuantConfig(activation_bits=6).activation_quantizer == "lloyd_max"


def test_artifacts_without_the_new_fields_load_with_the_paper_values():
    restored = OrbitQuantConfig.from_dict({"weight_bits": 4, "activation_bits": 8})
    assert restored.rotation_rounds == 1
    assert restored.activation_quantizer == "lloyd_max"
    round_trip = OrbitQuantConfig.from_dict(OrbitQuantConfig(activation_bits=8).to_dict())
    assert round_trip.rotation_rounds == "auto"
    assert round_trip.activation_quantizer == "absmax_int8"


def test_paper_recipe_is_the_paper_method():
    from orbitquant import recipe

    paper = recipe("w4a8", paper=True)
    assert (paper.rotation_rounds, paper.activation_quantizer) == (1, "lloyd_max")
    assert paper.output_gain_correction is False
    assert recipe("w4a8").activation_quantizer == "absmax_int8"
    assert recipe("w4a4").rotation_rounds == "auto"
