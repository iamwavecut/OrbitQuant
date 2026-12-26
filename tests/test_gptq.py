from dataclasses import replace

import pytest
import torch

from orbitquant.codebooks.lloyd_max import get_codebook
from orbitquant.codebooks.stq import decode_stq
from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import (
    HessianCollector,
    gptq_round,
    load_rounded_codes,
    round_groups,
    stq_round,
    update_state_dict,
)
from orbitquant.layers import OrbitQuantLinear
from orbitquant.modeling import quantize_model
from orbitquant.packing import unpack_lowbit
from orbitquant.rotations.rpbh import get_rpbh_rotation

DIM = 64


def _config():
    return OrbitQuantConfig(
        weight_bits=4,
        activation_bits=4,
        block_size=DIM,
        target_policy="universal",
        runtime_mode="dequant_bf16",
    )


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(DIM, DIM, bias=False)
        self.k = torch.nn.Linear(DIM, 2 * DIM, bias=False)
        self.o = torch.nn.Linear(DIM, DIM, bias=False)

    def forward(self, x):
        return self.o(torch.tanh(self.q(x)) + self.k(x)[..., :DIM])


def _calibration(n=512):
    # Correlated inputs: a few strong directions plus noise, as in real activations.
    torch.manual_seed(1)
    basis = torch.randn(4, DIM)
    return torch.randn(n, 4) @ basis * 3 + 0.1 * torch.randn(n, DIM)


def test_gptq_beats_nearest_rounding_on_correlated_inputs():
    torch.manual_seed(0)
    weight = torch.randn(32, DIM)
    rotation = get_rpbh_rotation(dim=DIM, seed=0, block_size=DIM)
    x = rotation.apply_to_activations(_calibration())
    hessian = x.T @ x
    rotated = rotation.apply_to_weight(weight)
    codes, scale = gptq_round(rotated, hessian, bits=4)
    codebook = get_codebook(DIM, 4, 2)
    gptq = codebook.centroids[codes.long()] * scale[:, None]
    nearest = (
        codebook.centroids[codebook.quantize_indices(rotated / scale[:, None]).long()]
        * scale[:, None]
    )

    def error(approx):
        diff = rotated - approx
        return torch.sum((diff @ hessian) * diff) / torch.sum((rotated @ hessian) * rotated)

    assert codes.dtype == torch.uint8 and codes.shape == rotated.shape
    assert torch.equal(scale, rotated.norm(dim=1).to(torch.bfloat16).float())
    assert error(gptq) < 0.5 * error(nearest)


def test_hessian_collector_shares_one_hessian_per_group():
    block = _Block()
    config = _config()
    x = _calibration(64)
    with HessianCollector(block, [["q", "k"], ["o"]], config) as hessians:
        block(x)
    rotation = get_rpbh_rotation(dim=DIM, seed=config.rotation_seed, block_size=config.block_size)
    xr = rotation.apply_to_activations(x)
    torch.testing.assert_close(hessians["q"], xr.T @ xr)
    assert hessians["k"] is hessians["q"]
    assert hessians.tokens["q"] == 64
    assert not block.q._forward_pre_hooks


def test_rounded_codes_load_into_the_quantized_model():
    torch.manual_seed(0)
    block = _Block()
    config = replace(_config(), weight_quantizer="lloyd_max")
    groups = [["q", "k"], ["o"]]
    with HessianCollector(block, groups, config) as hessians:
        block(_calibration())
    codes = round_groups(block, groups, hessians, config)
    assert codes["q"].gptq_error < codes["q"].rtn_error
    quantize_model(block, config, quantization_device=None)
    load_rounded_codes(block, codes)
    module = block.k
    assert isinstance(module, OrbitQuantLinear)
    unpacked = unpack_lowbit(module.packed_weight_indices, bits=4, length=2 * DIM * DIM).reshape(
        2 * DIM, DIM
    )
    expected = unpack_lowbit(codes["k"].packed, bits=4, length=2 * DIM * DIM).reshape(2 * DIM, DIM)
    assert torch.equal(unpacked, expected)
    centroids = get_codebook(DIM, 4, 2).centroids
    dequantized = module._dequantize_weight(
        device=torch.device("cpu"), dtype=torch.float32, remember=False
    )
    torch.testing.assert_close(
        dequantized, centroids[expected.long()] * codes["k"].row_norms.float()[:, None]
    )


def test_zero_weights_have_no_error_and_zero_inputs_give_no_codes():
    # q and k output zero, so o sees only zeros: its codes would erase its weight.
    block = _Block()
    with torch.no_grad():
        block.q.weight.zero_()
        block.k.weight.zero_()
    config = _config()
    groups = [["q", "k"], ["o"]]
    with HessianCollector(block, groups, config) as hessians:
        block(_calibration())
    codes = round_groups(block, groups, hessians, config)
    assert list(codes) == ["q", "k"]
    assert codes["q"].rtn_error == codes["q"].gptq_error == 0.0


def test_sequential_rounding_writes_rounded_weights_back():
    torch.manual_seed(0)
    block = _Block()
    config = replace(_config(), weight_quantizer="lloyd_max")
    with HessianCollector(block, [["o"]], config) as hessians:
        block(_calibration())
    codes = round_groups(block, [["o"]], hessians, config, sequential=True)
    rotation = get_rpbh_rotation(dim=DIM, seed=config.rotation_seed, block_size=config.block_size)
    indices = unpack_lowbit(codes["o"].packed, bits=4, length=DIM * DIM).reshape(DIM, DIM).long()
    rounded = get_codebook(DIM, 4, 2).centroids[indices] * codes["o"].row_norms.float()[:, None]
    torch.testing.assert_close(block.o.weight.data, rotation.apply_inverse_to_weight(rounded))


def test_update_state_dict_keeps_shapes_and_dtypes():
    torch.manual_seed(0)
    block = _Block()
    config = _config()
    with HessianCollector(block, [["o"]], config) as hessians:
        block(_calibration())
    codes = round_groups(block, [["o"]], hessians, config)
    state = {
        "o.packed_weight_indices": torch.zeros(DIM * DIM // 2, dtype=torch.uint8),
        "o.row_norms": torch.zeros(DIM, dtype=torch.bfloat16),
    }
    with pytest.raises(ValueError, match="artifact config"):
        update_state_dict(state, codes)
    with pytest.raises(ValueError, match="lloyd_max artifact"):
        update_state_dict(state, codes, replace(config, weight_quantizer="lloyd_max"))
    update_state_dict(state, codes, config)
    assert state["o.packed_weight_indices"].shape == (DIM * DIM // 2,)
    assert state["o.row_norms"].dtype == torch.bfloat16
    assert torch.equal(state["o.packed_weight_indices"], codes["o"].packed)


def test_batched_rounding_matches_one_group_at_a_time():
    torch.manual_seed(0)
    rotation = get_rpbh_rotation(dim=DIM, seed=0, block_size=DIM)
    weights, hessians = [], []
    for seed in range(3):
        torch.manual_seed(seed)
        weights.append(rotation.apply_to_weight(torch.randn(16, DIM)))
        x = rotation.apply_to_activations(_calibration(256) + seed)
        hessians.append(x.T @ x)
    codes, scale = gptq_round(torch.stack(weights), torch.stack(hessians), bits=4)
    for g in range(3):
        one_codes, one_scale = gptq_round(weights[g], hessians[g], bits=4)
        assert torch.equal(codes[g], one_codes)
        assert torch.equal(scale[g], one_scale)


def test_round_groups_batches_same_shape_groups():
    torch.manual_seed(0)
    blocks = torch.nn.ModuleList([_Block() for _ in range(3)])
    config = _config()
    groups = [[f"{i}.q", f"{i}.k"] for i in range(3)] + [[f"{i}.o"] for i in range(3)]
    x = _calibration()
    with HessianCollector(blocks, groups, config) as hessians:
        for block in blocks:
            block(x)
    batched = round_groups(blocks, groups, hessians, config, release=False, batch=8)
    single = round_groups(blocks, groups, hessians, config, batch=1)
    for name, codes in batched.items():
        assert torch.equal(codes.packed, single[name].packed)
        assert torch.equal(codes.row_norms, single[name].row_norms)


def test_damping_grows_until_the_hessian_factorizes():
    torch.manual_seed(0)
    rotation = get_rpbh_rotation(dim=DIM, seed=0, block_size=DIM)
    weight = rotation.apply_to_weight(torch.randn(8, DIM))
    hessian = torch.eye(DIM)
    # Four negative eigenvalues of -0.5: positive definite only from about 0.55 relative damping.
    hessian[range(DIM - 4, DIM), range(DIM - 4, DIM)] = -0.5
    codes, scale, damping = gptq_round(weight, hessian, bits=4, return_damping=True)
    assert codes.shape == weight.shape
    assert damping.item() == pytest.approx(1.0)


def _stq_error(weight, hessian, tiles, norm, bits):
    decoded = decode_stq(
        tiles.reshape(-1, tiles.shape[-1]),
        bits=bits,
        out_features=weight.shape[1],
        in_features=weight.shape[2],
    )
    diff = weight[0] - decoded * norm[0, :, None] * weight.shape[2] ** -0.5
    energy = ((weight[0] @ hessian[0]) * weight[0]).sum()
    return (((diff @ hessian[0]) * diff).sum() / energy).item()


@pytest.mark.parametrize("bits", [2, 4])
def test_sweeps_lower_the_output_error_of_stq_tiles(bits):
    x = _calibration(2048)
    torch.manual_seed(2)
    weight, hessian = torch.randn(1, 2 * DIM, DIM), (x.T @ x)[None]
    errors = []
    for sweeps in (0, 1, 2):
        tiles, decoded, norm, _ = stq_round(weight, hessian, bits=bits, sweeps=sweeps)
        errors.append(_stq_error(weight, hessian, tiles, norm, bits))
        diff = weight - decoded * norm[:, :, None]
        own = ((diff @ hessian) * diff).sum() / ((weight @ hessian) * weight).sum()
        assert errors[-1] == pytest.approx(own.item(), rel=1e-3)
    assert errors[1] < 0.95 * errors[0]
    assert errors[2] <= errors[1] * 1.001


def test_shrinking_helps_an_expert_with_few_tokens():
    config = replace(_config(), weight_bits=2, lowbit_boundary_protection=0)
    torch.manual_seed(3)
    experts = torch.nn.ModuleList(torch.nn.Linear(DIM, DIM, bias=False) for _ in range(4))
    names = [str(i) for i in range(4)]
    data = _calibration(4096)
    fresh, errors = data[2048:], []
    for tokens in (0, 256):
        with HessianCollector(experts, [[name] for name in names], config) as hessians:
            for expert, x in zip(experts, data[:1552].split([512, 512, 512, 16]), strict=True):
                expert(x)
        hessians.shrink(names, tokens)
        assert hessians.tokens["3"] == 16 + tokens
        rounded = torch.nn.ModuleList([torch.nn.Linear(DIM, DIM, bias=False)])
        rounded[0].weight.data = experts[3].weight.data.clone()
        codes = round_groups(experts, [["3"]], hessians, config)
        quantize_model(rounded, config)
        load_rounded_codes(rounded, {"0": codes["3"]})
        error = rounded[0](fresh) - experts[3](fresh)
        errors.append((error.square().sum() / experts[3](fresh).square().sum()).item())
    assert errors[1] < errors[0]


def test_shrinking_twice_adds_the_tokens_of_both_times():
    hessians = []
    for steps in ((64, 64), (128,)):
        with HessianCollector(_Block(), [["q"]], _config()) as collector:
            collector.model.q(_calibration(64))
        for tokens in steps:
            collector.shrink(["q"], tokens)
        hessians.append(collector["q"])
    torch.testing.assert_close(*hessians)


def test_shrinking_adds_tokens_of_the_common_input():
    model = _Block()
    x = _calibration(64)
    with HessianCollector(model, [["q"], ["k"], ["o"]], _config()) as hessians:
        model.q(x)
        model.k(2 * x[:16])
    before = {name: hessians[name].clone() for name in ("q", "k")}
    hessians.shrink(["q", "k", "o"], 80)
    mean = (before["q"] + before["k"]) / 80
    torch.testing.assert_close(hessians["q"], before["q"] + 80 * mean, rtol=1e-5, atol=1e-3)
    # "o" read nothing: only the common part.
    torch.testing.assert_close(hessians["o"], 80 * mean, rtol=1e-5, atol=1e-3)
    changed = hessians["k"].clone()
    hessians.shrink(["k"], 16, toward="identity")
    # It has read 16 tokens and got 80 above: 16 more are a sixth of its own level.
    level = changed.diagonal().mean() / 6
    expected = changed + level * torch.eye(DIM)
    torch.testing.assert_close(hessians["k"], expected, rtol=1e-5, atol=1e-3)
    with pytest.raises(ValueError, match="toward"):
        hessians.shrink(["k"], 1, toward="median")
