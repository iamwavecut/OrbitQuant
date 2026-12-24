import hashlib
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from orbitquant.artifacts.manifest import OrbitQuantManifest
from orbitquant.codebooks.stq import (
    UNIT_SCALE,
    decode_stq,
    get_stq_codebook,
    pack_stq_windows,
    tile_slot_positions,
    unpack_stq_windows,
)
from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import HessianCollector, load_rounded_codes, round_groups
from orbitquant.kernels.mps import mps_metal_available
from orbitquant.kernels.native_packed_matmul import native_stq_available
from orbitquant.layers import OrbitQuantLinear
from orbitquant.modeling import quantize_model
from orbitquant.recipes import recipe
from orbitquant.trellis import _viterbi, encode_stq, search_stq_windows

BITS = (2, 3, 4)


def _cuda_triton_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from orbitquant.kernels import triton_stq  # noqa: F401
    except ImportError:
        return False
    return True


def _half(value: int) -> np.float16:
    return np.array([value], dtype=np.uint16).view(np.float16)[0]


def _half_pair(product: int) -> float:
    return float(np.float16(_half(product & 0xFFFF) + _half(product >> 16))) * 4096.0


def _reference_tile(tile_bytes: bytes, bits: int) -> np.ndarray:
    """One tile ``[output, input]`` in codebook units, read bit by bit from the format text."""
    words = np.frombuffer(tile_bytes, dtype="<u4")
    stream = [int(word) >> (31 - bit) & 1 for word in words for bit in range(32)]
    tile = np.zeros((16, 16), dtype=np.float32)
    for lane in range(32):
        for j in range(8):
            slot = 8 * lane + j
            end = ((slot | 1 if bits == 2 else slot) + 1) * bits
            window = 0
            for at in range(end - 16, end):
                window = window << 1 | stream[at % len(stream)]
            if bits == 2:
                product = window * 0x3B22BE15 & 0xFFFFFFFF
                rotated = (product << 3 | product >> 29) & 0xFFFFFFFF
                value = _half_pair(rotated & 0x8ECE8C03 if slot % 2 else product & 0x8ED78C13)
            else:
                value = _half_pair((window & 0x7FFF) * 0x3FED4CEF & 0x8FF08FF0)
            tile[lane // 4 + 8 * (j // 4), 2 * (lane % 4) + (0, 1, 8, 9)[j % 4]] = value
    return tile


def _relative_error(approx: torch.Tensor, exact: torch.Tensor) -> float:
    return float((approx - exact).square().sum() / exact.square().sum())


@pytest.mark.parametrize("bits", BITS)
def test_decoder_follows_the_format_bit_by_bit(bits):
    rng = np.random.default_rng(bits)
    data = rng.integers(0, 256, 32 * 48 * bits // 8, dtype=np.uint8)
    decoded = decode_stq(torch.from_numpy(data), bits=bits, out_features=32, in_features=48)
    size = 32 * bits
    for index in range(6):
        row, column = divmod(index, 3)
        expected = _reference_tile(data[index * size : (index + 1) * size].tobytes(), bits)
        actual = decoded[16 * row : 16 * row + 16, 16 * column : 16 * column + 16]
        torch.testing.assert_close(
            actual, torch.from_numpy(expected) * UNIT_SCALE[bits], rtol=0, atol=0
        )


@pytest.mark.parametrize("bits", BITS)
def test_int8_codes_approximate_the_weights(bits):
    codebook = get_stq_codebook(bits)
    values = codebook.int8_table.float() * codebook.int8_scale
    assert codebook.int8_table.abs().max() == 127
    assert (values - codebook.table).abs().max() <= 0.501 * codebook.int8_scale


def test_tile_slots_are_a_permutation():
    assert torch.equal(tile_slot_positions().sort().values, torch.arange(256))


@pytest.mark.parametrize(("bits", "limit"), [(2, 0.075), (3, 0.0195), (4, 0.0052)])
def test_search_reaches_the_trellis_error_on_gaussian_weights(bits, limit):
    codebook = get_stq_codebook(bits)
    weight = torch.randn(16, 128, generator=torch.Generator().manual_seed(bits))
    packed = encode_stq(weight, bits=bits)
    assert packed.numel() == weight.numel() * bits // 8
    windows = unpack_stq_windows(packed, codebook)
    assert torch.equal(pack_stq_windows(windows, codebook).reshape(-1), packed)
    decoded = decode_stq(packed, bits=bits, out_features=16, in_features=128)
    assert _relative_error(decoded, weight) < limit


@pytest.mark.parametrize("bits", BITS)
def test_search_is_optimal_for_its_closing_window(bits):
    # Any other walk through the same closing window, here one with a changed step, costs more.
    codebook = get_stq_codebook(bits)
    slots = torch.randn(1, 256, generator=torch.Generator().manual_seed(9))
    windows = search_stq_windows(slots, codebook)
    steps, values = codebook.windows_per_tile, codebook.values_per_window
    best = (codebook.table[windows[0]].reshape(-1) - slots[0]).square().sum()
    table = codebook.table.T.contiguous()
    pushed = slots.clone()
    pushed[0, 100:108] += 3.0
    other = _viterbi(
        pushed.reshape(1, steps, values),
        table,
        table.square().sum(0),
        codebook,
        range(steps),
        windows[:, -1],
    )
    assert not torch.equal(other, windows)
    assert (codebook.table[other[0]].reshape(-1) - slots[0]).square().sum() > best


def _devices():
    return [
        pytest.param("mps", marks=pytest.mark.skipif(not mps_metal_available(), reason="MPS")),
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA, Triton")
        ),
    ]


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("device", _devices())
def test_device_search_finds_the_reference_windows(device, bits):
    codebook = get_stq_codebook(bits)
    slots = torch.randn(8, 256, generator=torch.Generator().manual_seed(1))
    windows = search_stq_windows(slots.to(device), codebook).cpu()
    reference = search_stq_windows(slots, codebook)
    error, expected = (
        (codebook.table[w].reshape(8, 256) - slots).square().sum(1) for w in (windows, reference)
    )
    torch.testing.assert_close(error, expected, rtol=1e-5, atol=0)


@pytest.mark.skipif(not native_stq_available(), reason="native CPU package with STQ required")
@pytest.mark.parametrize("bits", BITS)
def test_native_cpu_codec_matches_the_reference(bits):
    from orbitquant.kernels.native_packed_matmul import (
        decode_stq_with_native_kernel,
        encode_stq_with_native_kernel,
    )

    codebook = get_stq_codebook(bits)
    weight = torch.randn(32, 64, generator=torch.Generator().manual_seed(2))
    packed = encode_stq_with_native_kernel(weight, bits=bits)
    slots = weight.reshape(2, 16, 4, 16).transpose(1, 2).reshape(-1, 256)[:, tile_slot_positions()]
    reference = codebook.table[search_stq_windows(slots, codebook)].reshape(-1, 256)
    decoded = decode_stq(packed, bits=bits, out_features=32, in_features=64)
    assert _relative_error(decoded, weight) == pytest.approx(
        _relative_error(reference, slots), rel=1e-4
    )
    scales = torch.rand(32)
    for dtype in (torch.float32, torch.bfloat16):
        native = decode_stq_with_native_kernel(
            packed, scales, bits=bits, out_features=32, in_features=64, dtype=dtype
        )
        assert torch.equal(native, (decoded * scales[:, None]).to(dtype))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not mps_metal_available(), reason="MPS required")
def test_metal_decoder_matches_the_reference(bits, dtype):
    from orbitquant.kernels.mps_stq import decode_stq_with_mps

    generator = torch.Generator().manual_seed(3)
    packed = torch.randint(0, 256, (48 * 80 * bits // 8,), dtype=torch.uint8, generator=generator)
    scales = torch.rand(48, generator=generator)
    shape = {"out_features": 48, "in_features": 80}
    decoded = decode_stq_with_mps(
        packed.to("mps"), scales.to("mps"), bits=bits, dtype=dtype, **shape
    )
    expected = decode_stq(packed, bits=bits, **shape) * scales[:, None]
    torch.testing.assert_close(decoded.cpu(), expected.to(dtype))


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA with Triton required")
def test_cuda_decoder_matches_the_int8_table(bits):
    from orbitquant.kernels.triton_stq import decode_stq_to_int8_with_triton

    packed = torch.randint(0, 256, (48 * 336 * bits // 8,), dtype=torch.uint8)
    shape = {"out_features": 48, "in_features": 336}
    decoded = decode_stq_to_int8_with_triton(packed.cuda(), bits=bits, **shape)
    assert torch.equal(decoded.cpu(), decode_stq(packed, bits=bits, int8=True, **shape))


@pytest.mark.parametrize(("weight_bits", "activation_bits"), [(2, 4), (3, 4), (4, 4), (4, 8)])
@pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA with Triton required")
def test_cuda_forward_matches_the_dense_reference(weight_bits, activation_bits):
    torch.manual_seed(0)
    linear = nn.Linear(512, 256)
    config = OrbitQuantConfig(weight_bits=weight_bits, activation_bits=activation_bits)
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p").cuda()
    x = torch.randn(40, 512, device="cuda", dtype=torch.bfloat16)
    fast = layer(x)
    assert layer.last_effective_runtime_mode == "triton_packed_matmul"
    layer.runtime_mode = "dequant_bf16"
    assert _relative_error(fast.float(), layer(x).float()) < 1e-3


def test_new_packages_default_to_stq_and_legacy_ones_stay_lloyd_max():
    assert OrbitQuantConfig().weight_quantizer == "stq"
    assert OrbitQuantConfig(weight_bits=2).weight_quantizer == "stq"
    assert OrbitQuantConfig(weight_bits=8).weight_quantizer == "lloyd_max"
    assert recipe("w4a4", paper=True).weight_quantizer == "lloyd_max"
    legacy = OrbitQuantConfig().to_dict()
    del legacy["weight_quantizer"]
    assert OrbitQuantConfig.from_dict(legacy).weight_quantizer == "lloyd_max"
    assert OrbitQuantConfig.from_dict(OrbitQuantConfig().to_dict()).weight_quantizer == "stq"
    with pytest.raises(ValueError, match="weight_quantizer"):
        OrbitQuantConfig(weight_quantizer="gptq")


def test_manifest_records_only_the_new_quantizer():
    fields = dict(
        source_model_id="m",
        source_revision="r",
        source_license="l",
        quantized_modules=[],
        skipped_modules=[],
    )
    new = OrbitQuantManifest.from_config(OrbitQuantConfig(), **fields).to_dict()
    old = OrbitQuantManifest.from_config(
        OrbitQuantConfig(weight_quantizer="lloyd_max"), **fields
    ).to_dict()
    assert new["weight_quantizer"] == "stq"
    assert "weight_quantizer" not in old
    assert OrbitQuantManifest.from_dict(new).weight_quantizer == "stq"
    assert OrbitQuantManifest.from_dict(old).weight_quantizer == "lloyd_max"


def _legacy_weight() -> torch.Tensor:
    grid = torch.arange(32 * 128, dtype=torch.float32).reshape(32, 128)
    return (grid * 0.37).sin() + 0.25 * (grid * 0.011).cos()


@pytest.mark.parametrize(
    ("bits", "digest"),
    [(2, "76dcb979cd3a039c"), (3, "7ea8f83306ce3354"), (4, "5e5cf28a3ae2ceef")],
)
def test_legacy_packages_keep_their_bytes_and_their_reading(bits, digest):
    # Digests of the packed codes OrbitQuant 0.19.1 wrote for this weight.
    config = OrbitQuantConfig(
        weight_bits=bits,
        activation_bits=4,
        runtime_mode="dequant_bf16",
        weight_quantizer="lloyd_max",
    )
    source = nn.Linear(128, 32, bias=False)
    source.weight.data = _legacy_weight()
    written = OrbitQuantLinear.from_linear(source, config=config, module_name="p")
    packed = written.packed_weight_indices.numpy().tobytes()
    assert hashlib.sha256(packed).hexdigest()[:16] == digest

    payload = config.to_dict()
    del payload["weight_quantizer"]
    loaded = OrbitQuantLinear.empty_from_linear(
        source, config=OrbitQuantConfig.from_dict(payload), module_name="p"
    )
    loaded.load_state_dict(written.state_dict())
    x = torch.randn(5, 128)
    assert torch.equal(loaded(x), written(x))


@pytest.mark.parametrize("bits", BITS)
def test_stq_layers_keep_the_tensor_shapes_and_lower_the_error(bits):
    torch.manual_seed(bits)
    linear = nn.Linear(256, 64, bias=False).requires_grad_(False)
    stq = OrbitQuantConfig(
        weight_bits=bits, activation_bits=4, runtime_mode="debug_no_activation_quant"
    )
    layers = {
        name: OrbitQuantLinear.from_linear(
            linear, config=replace(stq, weight_quantizer=name), module_name="p"
        )
        for name in ("stq", "lloyd_max")
    }
    shapes = {
        name: {key: value.shape for key, value in layer.state_dict().items()}
        for name, layer in layers.items()
    }
    assert shapes["stq"] == shapes["lloyd_max"]
    x = torch.randn(64, 256)
    errors = {name: _relative_error(layer(x), linear(x)) for name, layer in layers.items()}
    assert errors["stq"] < 0.75 * errors["lloyd_max"]


def test_shapes_without_whole_tiles_keep_lloyd_max_codes():
    config = OrbitQuantConfig(weight_bits=4, activation_bits=4, runtime_mode="dequant_bf16")
    layer = OrbitQuantLinear.from_linear(nn.Linear(64, 24), config=config, module_name="p")
    assert layer.weight_quantizer == "lloyd_max"
    assert layer(torch.randn(2, 64)).shape == (2, 24)


@pytest.mark.parametrize("bits", [2, 4])
def test_calibration_lowers_the_output_error_and_loads(bits):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(128, 64), nn.Linear(64, 32))
    mix = torch.randn(128, 128) * torch.logspace(0, -1.5, 128)
    config = OrbitQuantConfig(
        weight_bits=bits,
        activation_bits=4,
        runtime_mode="dequant_bf16",
        target_policy="universal",
        lowbit_boundary_protection=0,
        lowbit_interior_protection=False,
        modules_to_convert=["0", "1"],
    )
    groups = [["0"], ["1"]]
    with HessianCollector(model, groups, config) as hessians:
        model(torch.randn(512, 128) @ mix)
    codes = round_groups(model, groups, hessians, config)
    assert all(code.gptq_error < 0.7 * code.rtn_error for code in codes.values())
    quantize_model(model, config)
    load_rounded_codes(model, codes)
    assert torch.equal(model[0].packed_weight_indices.cpu(), codes["0"].packed.cpu())
    with pytest.raises(ValueError, match="stq module"):
        load_rounded_codes(model, {"0": replace(codes["0"], weight_quantizer="lloyd_max")})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_every_cuda_search_finds_the_same_windows(bits):
    from orbitquant.kernels.cuda_stq import cuda_stq_available, encode_stq_with_cuda

    assert cuda_stq_available(torch.device("cuda"))
    codebook = get_stq_codebook(bits)
    weight = torch.randn(64, 96, generator=torch.Generator().manual_seed(bits))
    slots = weight.reshape(4, 16, 6, 16).transpose(1, 2).reshape(-1, 256)[:, tile_slot_positions()]
    reference = pack_stq_windows(search_stq_windows(slots, codebook), codebook).reshape(-1)
    searched = pack_stq_windows(search_stq_windows(slots.cuda(), codebook), codebook).reshape(-1)

    packed = encode_stq_with_cuda(weight.cuda(), codebook).cpu()

    assert torch.equal(packed, reference)
    assert torch.equal(searched.cpu(), reference)


@pytest.mark.parametrize("bits", BITS)
def test_zero_rows_stay_zero(bits):
    torch.manual_seed(0)
    linear = nn.Linear(64, 48, bias=False)
    linear.weight.data[16:32] = 0
    linear.weight.data[36:48] = 0
    config = OrbitQuantConfig(weight_bits=bits, block_size=64)
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")
    assert layer.row_norms.isfinite().all()
    output = layer(torch.randn(3, 64))
    assert output.isfinite().all()
    assert not output[:, 16:32].any() and not output[:, 36:48].any()


def _packed_layer(in_features, out_features, bits=4, **options):
    config = OrbitQuantConfig(weight_bits=bits, block_size=8, **options)
    linear = nn.Linear(in_features, out_features, bias=False)
    return OrbitQuantLinear.from_linear(linear, config=config, module_name="p")


def test_fused_groups_take_the_format_their_layers_hold():
    from orbitquant.fused.groups import PackedGroup, RowSource

    root = nn.ModuleDict(
        {
            "tiles": _packed_layer(64, 32),
            "rows": _packed_layer(64, 40),
            "columns": _packed_layer(264, 32),
        }
    )

    def quantizer(*names):
        return PackedGroup.source_quantizer(
            [root[name] for name in names], [RowSource(name) for name in names]
        )

    assert quantizer("tiles") == "stq"
    # These layers hold Lloyd-Max codes although their config asks for STQ.
    assert quantizer("rows") == quantizer("columns") == "lloyd_max"
    with pytest.raises(ValueError, match="16-row tiles"):
        quantizer("tiles", "rows")


@pytest.mark.skipif(not _cuda_triton_available(), reason="CUDA with Triton required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("activation_quantizer", ["lloyd_max", "absmax_int8"])
def test_cuda_forward_takes_every_input_type_and_a_layer_left_on_the_host(
    dtype, activation_quantizer
):
    torch.manual_seed(0)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=8, activation_quantizer=activation_quantizer
    )
    linear = nn.Linear(512, 256).cuda()  # the search is slow on the CPU
    layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p").cpu()
    x = torch.randn(40, 512, dtype=dtype)
    reference = layer(x.float())
    output = layer(x.cuda())
    assert output.dtype == dtype
    assert _relative_error(output.float().cpu(), reference) < 2e-3


@pytest.mark.parametrize("weight_quantizer", ["stq", "lloyd_max"])
def test_quantization_ignores_the_default_device_of_the_user(weight_quantizer):
    linear = nn.Linear(256, 64)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=4, weight_quantizer=weight_quantizer
    )
    x = torch.randn(3, 256)
    expected = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")(x)
    tile_slot_positions.cache_clear()
    with torch.device("meta"):
        layer = OrbitQuantLinear.from_linear(linear, config=config, module_name="p")
        output = layer(x)
    assert torch.equal(output, expected)


@pytest.mark.skipif(
    not _cuda_triton_available() or torch.cuda.device_count() < 2, reason="two GPUs, Triton"
)
@pytest.mark.parametrize("weight_quantizer", ["stq", "lloyd_max"])
@pytest.mark.parametrize("activation_bits", [4, 8])
@pytest.mark.parametrize("rows", [2, 40])
def test_layers_run_on_a_gpu_that_is_not_the_current_one(weight_quantizer, activation_bits, rows):
    torch.manual_seed(0)
    config = OrbitQuantConfig(
        weight_bits=4, activation_bits=activation_bits, weight_quantizer=weight_quantizer
    )
    linear = nn.Linear(1024, 512)
    x = torch.randn(rows, 1024, dtype=torch.bfloat16)
    outputs = []
    for device in ("cuda:0", "cuda:1"):
        layer = OrbitQuantLinear.from_linear(
            linear, config=config, module_name="p", quantization_device=torch.device(device)
        )
        outputs.append(layer.to(device)(x.to(device)).cpu())
    assert torch.cuda.current_device() == 0
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-2, atol=1e-2)
