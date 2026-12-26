from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from orbitquant.codebooks.lloyd_max import LLOYD_MAX_BITS
from orbitquant.codebooks.stq import STQ_BITS, weight_width

try:
    from diffusers.quantizers.quantization_config import QuantizationConfigMixin
except Exception:
    try:
        from transformers.utils.quantization_config import QuantizationConfigMixin
    except Exception:

        class QuantizationConfigMixin:  # type: ignore[no-redef]
            """Fallback used when Hugging Face quantization mixins are unavailable."""


_SUPPORTED_BITS = set(LLOYD_MAX_BITS)
_SUPPORTED_WEIGHT_BITS = _SUPPORTED_BITS.union(STQ_BITS)
_STQ_RANGE = "a multiple of 1/8 bit from 1 to less than 8"
_SUPPORTED_RUNTIME_MODES = {
    "auto_fused",
    "dequant_bf16",
    "debug_no_quant",
    "debug_no_activation_quant",
    "triton_packed_matmul",
    "native_packed_matmul",
}
_SUPPORTED_ACTIVATION_KERNEL_BACKENDS = {
    "auto",
    "cpu",
    "mps",
    "triton_cuda",
    "triton_rocm",
    "triton_xpu",
}
_SUPPORTED_TARGET_POLICIES = {
    "auto",
    "universal",
    "generic_dit",
    "flux",
    "flux2",
    "z_image",
    "wan",
    "cogvideox",
    "hunyuan_video",
    "kandinsky6",
}
_SUPPORTED_TARGET_POLICY_VERSIONS = {1, 2}
_SUPPORTED_MODULE_DTYPES = {"bfloat16", "bf16", "float16", "fp16", "float32", "fp32"}
_SUPPORTED_CODEBOOK_DTYPES = {"float32", "fp32"}
_SUPPORTED_ROW_NORM_DTYPES = {"bfloat16", "bf16"}
_SUPPORTED_ACTIVATION_NORM_DTYPES = {"float32", "fp32"}
_SUPPORTED_WEIGHT_PACK_DTYPES = {"uint8"}
_SUPPORTED_ADALN_POLICIES = {"int4_rtn"}
_SUPPORTED_ACTIVATION_QUANTIZERS = {"lloyd_max", "absmax_int8"}
_SUPPORTED_WEIGHT_QUANTIZERS = {"lloyd_max", "stq"}
_SUPPORTED_ADALN_SCALES = {"absmax", "mse"}
_MAX_OUTLIER_CHANNELS = 64
# Formats that this version reads: 1 has Lloyd-Max weights, 2 (from 0.20 on) has STQ weights. In 3
# the 6-bit weights of a package with STQ are STQ tiles too, not Lloyd-Max codes.
ARTIFACT_FORMAT_VERSION = 3


class _QuantMethodName(str):
    @property
    def value(self) -> str:
        return str(self)


@dataclass
class OrbitQuantConfig(QuantizationConfigMixin):
    """Serializable OrbitQuant configuration.

    The class intentionally stays independent from Diffusers/Transformers at the
    core layer so tests and artifact tools can run without importing those large
    packages. The HF adapter wraps this shape when those libraries are present.
    """

    weight_bits: int | float = 4
    activation_bits: int = 4
    quant_method: str = "orbitquant"
    rotation: str = "rpbh"
    rotation_seed: int = 0
    block_size: int | str = "paper"
    # 1 is the paper's single RPBH round. 2 adds an independent first RPBH round
    # in front of it on every projection; "auto" (default) adds it only where the
    # block is narrower than 512 (d = 3360 gives h = 32, d = 3840 gives h = 256).
    # On Z-Image W4A4 "auto" lowers LPIPS against BF16 from 0.438 to 0.348. See
    # orbitquant.rotations.rpbh. Loaded artifacts without the field are read as 1.
    rotation_rounds: int | str = "auto"
    codebook: str = "lloyd_max"
    codebook_version: int = 3
    codebook_dtype: str = "float32"
    row_norm_dtype: str = "bfloat16"
    activation_norm_dtype: str = "float32"
    activation_eps: float = 1e-10
    # "lloyd_max" is the paper's activation codebook. "absmax_int8" (8-bit
    # activations only) quantizes the rotated input to INT8 with one absmax scale
    # per token, the numerics of the fused runtime's 8-bit activations, on every
    # backend; CUDA runs it as an INT8 GEMM against the packed weights. "auto"
    # (default) resolves to "absmax_int8" at 8 bits, where CUDA has no Lloyd-Max
    # INT8 GEMM, and to "lloyd_max" below. Loaded artifacts without the field
    # are read as "lloyd_max".
    activation_quantizer: str = "auto"
    # "lloyd_max" is the paper's weight codebook: every weight rounds to the nearest
    # centroid. "stq" codes 16x16 tiles of the same rotated weights as trellis paths
    # (orbitquant.codebooks.stq): the packed size is the same and the squared weight error
    # is 1.7 to 2.1 times lower at 2 to 4 bits, but quantization runs a trellis search. STQ takes
    # every multiple of 1/8 bit from 1 to less than 8 bits. "auto" (default) resolves to
    # "lloyd_max" if all weights have 8 bits and to "stq" otherwise. Projections of 8 bits or with
    # a dimension not divisible by 16 keep Lloyd-Max codes. Loaded artifacts without the field
    # are read as "lloyd_max".
    weight_quantizer: str = "auto"
    weight_pack_dtype: str = "uint8"
    target_policy: str = "auto"
    # Layer-classification revision. 1 detects AdaLN projections by module-name
    # tokens only, which quantizes norm1/norm2.linear in CogVideoX, HunyuanVideo,
    # SD3 and PixArt as OrbitQuant linears. 2 also detects them, and input
    # embedders, by the class of the parent module, and resolves CogVideoX and
    # HunyuanVideo to their own policies. Loaded artifacts without the field are
    # read as 1 so their packed module set stays the one they were written with.
    target_policy_version: int = 2
    adaln_policy: str = "int4_rtn"
    adaln_group_size: int = 64
    # INT4 group scale of AdaLN weights. "absmax" is absmax / 7 (code -8 unused);
    # "mse" picks, per group, the BF16 scale with the lowest squared error from
    # absmax x [0.6, 1.15] / {7, 7.5, 8}, absmax / 7 included. Offline only: the
    # packed format and the runtime are the same.
    adaln_scale: str = "absmax"
    # Opt-in: divide the BF16 row norms by E<u,Q(u)> of the weight and the
    # activation codebooks. Lloyd-Max codes shrink a unit vector by that factor
    # (0.9905 per side at 4 bits, 0.9655 at 3, 0.8826 at 2), which scales an
    # aligned output by its product; for uncorrelated weight and input rows the
    # uncorrected output is already the conditional mean. On Z-Image it raised
    # LPIPS against BF16 at W2A4 and lowered it at no tested width, so it stays off.
    output_gain_correction: bool = False
    modules_to_convert: list[str] = field(default_factory=list)
    modules_to_use_adaln: list[str] = field(default_factory=list)
    modules_to_not_convert: list[str] = field(default_factory=list)
    modules_dtype_dict: dict[str, list[str]] = field(default_factory=dict)
    # Opt-in, calibration-derived: per exact module name, input channels kept out
    # of the quantizer. A massive activation channel (hundreds of times the
    # token RMS) dominates the per-token norm and leaves the other channels a
    # few codebook levels; these columns run as a BF16 side GEMM instead. Find
    # them with orbitquant.outliers.find_outlier_channels.
    outlier_channels: dict[str, list[int]] = field(default_factory=dict)
    # Opt-in, calibration-derived: weight bits per exact module name, in place of weight_bits and
    # of the low-bit protection. orbitquant.calibration.plan_bits makes them for one size limit.
    module_bits: dict[str, int | float] = field(default_factory=dict)
    # ``to_dict`` writes the lowest version that describes the weights. A reader refuses a version
    # above its own.
    artifact_format_version: int = field(default=ARTIFACT_FORMAT_VERSION, compare=False)
    runtime_mode: str = "auto_fused"
    activation_kernel_backend: str = "auto"
    packed_matmul_block_m: int = 64
    packed_matmul_block_n: int = 64
    packed_matmul_block_k: int = 128
    packed_matmul_num_warps: int = 4
    weight_row_tile_size: int = 256
    # Opt-in: keep a persistent INT8 copy of each W4A4 weight on CUDA (twice
    # the packed size) so the cuBLASLt path skips its per-forward decode.
    w4a4_int8_weight_cache: bool = False
    # Low-bit boundary protection: at 2-bit weights the per-layer quantization
    # error sits at the scalar Lloyd-Max floor (~34% relative) and deep DiT
    # stacks fail cumulatively, with the first/last blocks acting as error
    # amplifiers (measured on Ideogram-v4: protecting 4 boundary blocks turns
    # noise back into coherent images). "auto" protects
    # lowbit_protected_blocks boundary blocks plus all out-of-block modules
    # when weight_bits <= 2 and does nothing for higher widths; an int forces
    # that block count; 0 disables protection.
    lowbit_boundary_protection: int | str = "auto"
    lowbit_protected_blocks: int = 4
    lowbit_protected_bits: int = 4
    # Universal models at 2 bits or less use a conservative mixed-bit interior by default:
    # separate Q/K projections keep weight_bits while V/output/FFN projections use W3.
    # Known model policies keep their existing paper-aligned recipes. True
    # forces this policy for any target; False disables it.
    lowbit_interior_protection: bool | str = "auto"
    # Fused-block checkpoints (orbitquant.fused): family, layout version and group kinds. The
    # loader rebuilds the fused groups from it before the weights load.
    fused_layout: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.weight_bits not in _SUPPORTED_WEIGHT_BITS:
            raise ValueError(f"weight_bits must be 8 or {_STQ_RANGE}, got {self.weight_bits}")
        self.weight_bits = weight_width(self.weight_bits)
        if self.activation_bits not in _SUPPORTED_BITS:
            raise ValueError(f"activation_bits must be one of {sorted(_SUPPORTED_BITS)}")
        if self.quant_method != "orbitquant":
            raise ValueError("quant_method must be 'orbitquant'")
        self.quant_method = _QuantMethodName(self.quant_method)
        if self.rotation != "rpbh":
            raise ValueError("only RPBH rotation is implemented")
        if self.rotation_rounds not in (1, 2, "auto") or isinstance(self.rotation_rounds, bool):
            raise ValueError("rotation_rounds must be 1, 2 or 'auto'")
        if self.codebook != "lloyd_max":
            raise ValueError("only Lloyd-Max codebooks are implemented")
        if self.codebook_version not in {1, 2, 3}:
            raise ValueError("codebook_version must be 1, 2 or 3")
        if self.codebook_dtype.lower() not in _SUPPORTED_CODEBOOK_DTYPES:
            raise ValueError("codebook_dtype must be 'float32'")
        if self.row_norm_dtype.lower() not in _SUPPORTED_ROW_NORM_DTYPES:
            raise ValueError("row_norm_dtype must be 'bfloat16'")
        if self.activation_norm_dtype.lower() not in _SUPPORTED_ACTIVATION_NORM_DTYPES:
            raise ValueError("activation_norm_dtype must be 'float32'")
        if self.activation_quantizer == "auto":
            self.activation_quantizer = (
                "absmax_int8" if self.activation_bits == 8 else "lloyd_max"
            )
        if self.activation_quantizer not in _SUPPORTED_ACTIVATION_QUANTIZERS:
            raise ValueError(
                "activation_quantizer must be one of "
                f"{sorted(_SUPPORTED_ACTIVATION_QUANTIZERS)}"
            )
        if self.activation_quantizer == "absmax_int8" and self.activation_bits != 8:
            raise ValueError("activation_quantizer='absmax_int8' requires activation_bits=8")
        self.module_bits = {str(k): weight_width(v) for k, v in self.module_bits.items()}
        widths = {self.weight_bits, *self.module_bits.values()}
        if not _SUPPORTED_WEIGHT_BITS.issuperset(widths):
            wrong = sorted(widths - _SUPPORTED_WEIGHT_BITS)
            raise ValueError(f"module_bits must be 8 or {_STQ_RANGE}, got {wrong}")
        if self.weight_quantizer == "auto":
            self.weight_quantizer = "lloyd_max" if widths.isdisjoint(STQ_BITS) else "stq"
        if self.weight_quantizer not in _SUPPORTED_WEIGHT_QUANTIZERS:
            raise ValueError(
                f"weight_quantizer must be one of {sorted(_SUPPORTED_WEIGHT_QUANTIZERS)}"
            )
        if widths.isdisjoint(STQ_BITS):
            # STQ has no other widths. dataclasses.replace() also passes the choice of "auto" for
            # the width before.
            self.weight_quantizer = "lloyd_max"
        if self.weight_quantizer != "stq" and not _SUPPORTED_BITS.issuperset(widths):
            wrong = sorted(widths - _SUPPORTED_BITS)
            raise ValueError(f"widths of {wrong} bits need weight_quantizer='stq'")
        if self.weight_pack_dtype.lower() not in _SUPPORTED_WEIGHT_PACK_DTYPES:
            raise ValueError("weight_pack_dtype must be 'uint8'")
        if self.adaln_policy not in _SUPPORTED_ADALN_POLICIES:
            raise ValueError("adaln_policy must be 'int4_rtn'")
        if self.runtime_mode not in _SUPPORTED_RUNTIME_MODES:
            raise ValueError(f"runtime_mode must be one of {sorted(_SUPPORTED_RUNTIME_MODES)}")
        if self.activation_kernel_backend not in _SUPPORTED_ACTIVATION_KERNEL_BACKENDS:
            raise ValueError(
                "activation_kernel_backend must be one of "
                f"{sorted(_SUPPORTED_ACTIVATION_KERNEL_BACKENDS)}"
            )
        for field_name in (
            "packed_matmul_block_m",
            "packed_matmul_block_n",
            "packed_matmul_block_k",
            "packed_matmul_num_warps",
            "weight_row_tile_size",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if self.target_policy not in _SUPPORTED_TARGET_POLICIES:
            raise ValueError(f"target_policy must be one of {sorted(_SUPPORTED_TARGET_POLICIES)}")
        if self.target_policy_version not in _SUPPORTED_TARGET_POLICY_VERSIONS:
            raise ValueError(
                "target_policy_version must be one of "
                f"{sorted(_SUPPORTED_TARGET_POLICY_VERSIONS)}"
            )
        if self.adaln_group_size <= 0:
            raise ValueError("adaln_group_size must be positive")
        if self.adaln_scale not in _SUPPORTED_ADALN_SCALES:
            raise ValueError(f"adaln_scale must be one of {sorted(_SUPPORTED_ADALN_SCALES)}")
        if not isinstance(self.output_gain_correction, bool):
            raise ValueError("output_gain_correction must be a boolean")
        if not isinstance(self.w4a4_int8_weight_cache, bool):
            raise ValueError("w4a4_int8_weight_cache must be a boolean")
        if self.lowbit_boundary_protection != "auto":
            if not isinstance(self.lowbit_boundary_protection, int) or isinstance(
                self.lowbit_boundary_protection, bool
            ):
                raise ValueError("lowbit_boundary_protection must be 'auto' or an int >= 0")
            if self.lowbit_boundary_protection < 0:
                raise ValueError("lowbit_boundary_protection must be 'auto' or an int >= 0")
        if self.lowbit_protected_blocks < 0:
            raise ValueError("lowbit_protected_blocks must be >= 0")
        if not 2 <= self.lowbit_protected_bits <= 8:
            raise ValueError("lowbit_protected_bits must be in [2, 8]")
        if self.lowbit_interior_protection != "auto" and not isinstance(
            self.lowbit_interior_protection, bool
        ):
            raise ValueError("lowbit_interior_protection must be 'auto' or a boolean")
        normalized_outliers: dict[str, list[int]] = {}
        for module_name, channels in self.outlier_channels.items():
            values = sorted({int(channel) for channel in channels})
            if not values or values[0] < 0 or len(values) > _MAX_OUTLIER_CHANNELS:
                raise ValueError(
                    "outlier_channels entries must list 1 to "
                    f"{_MAX_OUTLIER_CHANNELS} non-negative channel indices"
                )
            normalized_outliers[str(module_name)] = values
        self.outlier_channels = normalized_outliers
        normalized_dtype_dict: dict[str, list[str]] = {}
        for dtype_name, module_names in self.modules_dtype_dict.items():
            normalized_dtype = dtype_name.lower()
            if normalized_dtype not in _SUPPORTED_MODULE_DTYPES:
                raise ValueError(
                    "modules_dtype_dict keys must be one of "
                    f"{sorted(_SUPPORTED_MODULE_DTYPES)}"
                )
            normalized_dtype_dict[normalized_dtype] = list(module_names)
        self.modules_dtype_dict = normalized_dtype_dict

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        # OrbitQuant 0.19 and older read Lloyd-Max weights, but reject a configuration with this
        # key. ``from_dict`` reads a missing key as "lloyd_max".
        if self.weight_quantizer == "lloyd_max":
            del values["weight_quantizer"]
        if not self.module_bits:
            del values["module_bits"]  # OrbitQuant 0.22 and older reject the key
        values["artifact_format_version"] = 1
        if self.weight_quantizer == "stq":
            tiles = self._may_have_6_bits() and self.stores_stq(6)
            values["artifact_format_version"] = 3 if tiles else 2
        return values

    def _may_have_6_bits(self) -> bool:
        return 6 in {self.weight_bits, self.lowbit_protected_bits, *self.module_bits.values()}

    def stores_stq(self, bits: int | float) -> bool:
        """Whether weights of this width are STQ tiles where the projection allows them."""
        if self.weight_quantizer != "stq" or bits not in STQ_BITS:
            return False
        return bits != 6 or self.artifact_format_version >= 3

    def to_diff_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def to_json_string(self, use_diff: bool = True) -> str:
        payload = self.to_diff_dict() if use_diff else self.to_dict()
        return json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def to_json_file(self, json_file_path: str | Path, use_diff: bool = True) -> None:
        Path(json_file_path).write_text(self.to_json_string(use_diff=use_diff), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrbitQuantConfig:
        values = dict(data)
        values.pop("_class_name", None)
        values.pop("_diffusers_version", None)
        # Every artifact with STQ weights states its version. A dict that names a weight quantizer
        # without one comes from a user.
        latest = ARTIFACT_FORMAT_VERSION if "weight_quantizer" in values else 1
        version = int(values.setdefault("artifact_format_version", latest))
        unknown = sorted(values.keys() - {option.name for option in fields(cls)})
        if version > ARTIFACT_FORMAT_VERSION or unknown:
            detail = f"format {version}" + (f", unknown options {unknown}" if unknown else "")
            raise ValueError(
                f"this release cannot read the OrbitQuant configuration ({detail}): a newer "
                "release wrote it (`pip install -U orbitquant`), or an option is misspelt"
            )
        # Artifacts produced before codebook versioning used the legacy v1
        # centroids. Preserve their packed-index interpretation on load.
        values.setdefault("codebook_version", 1)
        # Artifacts written before mixed-bit interior protection contain W2
        # payloads for every unprotected interior module.
        values.setdefault("lowbit_interior_protection", False)
        # Artifacts written before parent-class AdaLN detection were classified
        # by module-name tokens only.
        values.setdefault("target_policy_version", 1)
        # Artifacts written before these options existed used the paper's single
        # RPBH round and Lloyd-Max activation codes.
        values.setdefault("rotation_rounds", 1)
        values.setdefault("activation_quantizer", "lloyd_max")
        values.setdefault("weight_quantizer", "lloyd_max")
        config = cls(**values)
        if not config._may_have_6_bits():
            # The versions differ only in 6-bit weights. A later change of this configuration to
            # 6 bits is for a new model.
            config.artifact_format_version = ARTIFACT_FORMAT_VERSION
        return config
