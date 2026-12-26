import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from orbitquant.calibration import round_blocks
from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import HessianCollector, load_rounded_codes, round_groups
from orbitquant.modeling import quantize_model

DIM = 64
GROUPS = [["q", "k"], ["o"], ["up"], ["down"]]


class _Cache:
    """As a cache of Transformers: it grows with every run of a block that gets it."""

    def __init__(self):
        self.runs = 0

    def get_seq_length(self):
        return self.runs


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.o = (nn.Linear(DIM, DIM, bias=False) for _ in range(3))
        self.up = nn.Linear(DIM, 2 * DIM, bias=False)
        self.down = nn.Linear(2 * DIM, DIM, bias=False)

    def forward(self, hidden_states, scale, use_cache=True, cache=None):
        if cache is not None:
            cache.runs += 1
        x = hidden_states
        x = x + self.o(torch.sigmoid(self.q(x)) * self.k(x)) * scale
        return x + self.down(torch.relu(self.up(x))) * scale, "attention weights"


class _Model(nn.Module):
    def __init__(self, count=3):
        super().__init__()
        self.blocks = nn.ModuleList(_Block() for _ in range(count))

    def forward(self, x):
        for block in self.blocks:
            x, _ = block(x, scale=0.5)
        return x


def _config(**changes):
    config = OrbitQuantConfig(
        weight_bits=2,
        activation_bits=8,
        block_size=DIM,
        target_policy="universal",
        runtime_mode="dequant_bf16",
        modules_to_convert=["blocks.*"],
        lowbit_boundary_protection=0,
        lowbit_interior_protection=False,
    )
    return replace(config, **changes)


def _inputs(count, seed):
    basis = torch.randn(12, DIM, generator=torch.Generator().manual_seed(7))
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(count, 256, 12, generator=generator) @ basis
    return x + 0.3 * torch.randn(count, 256, DIM, generator=generator)


def _error(model, codes, config, x):
    quantized = copy.deepcopy(model)
    quantize_model(quantized, config, quantization_device=None)
    load_rounded_codes(quantized, codes)
    with torch.no_grad():
        expected = model(x)
        return ((quantized(x) - expected).square().sum() / expected.square().sum()).item()


@pytest.mark.parametrize("quantizer", ["stq", "lloyd_max"])
def test_blocks_fitted_to_the_original_are_closer_to_it(quantizer):
    torch.manual_seed(0)
    model, config = _Model(), _config(weight_quantizer=quantizer)
    before = copy.deepcopy(model.state_dict())
    blocks = [f"blocks.{i}" for i in range(3)]
    batches, held_out = [{"x": x[None]} for x in _inputs(24, 1)], _inputs(4, 2)
    errors = {}
    for fit in (False, True):
        codes = round_blocks(model, blocks, GROUPS, batches, config, fit=fit)
        assert sorted(codes) == sorted(f"{b}.{n}" for b in blocks for g in GROUPS for n in g)
        errors[fit] = _error(model, codes, config, held_out)
    assert errors[True] < 0.95 * errors[False]
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_a_fit_leaves_outlier_channels_to_their_source_columns():
    torch.manual_seed(0)
    block, config = _Block(), _config(outlier_channels={"o": [3, 9]})
    block.k.weight.data[[3, 9]] *= 20
    original, x = copy.deepcopy(block), _inputs(1, 1)
    with torch.no_grad():
        block.q.weight.mul_(1.3)  # the part of the block that differs from the original
        with HessianCollector(block, [["o"]], config, {"o": original.o}) as hessians:
            original(x, scale=1.0)
            block(x, scale=1.0)
        seen = {}
        for name, module in (("original", original), ("block", block)):
            handle = module.o.register_forward_pre_hook(
                lambda _m, args, name=name: seen.__setitem__(name, args[0].reshape(-1, DIM))
            )
            module(x, scale=1.0)
            handle.remove()
        # The best weight for the masked input, beside the source columns of the outliers.
        masked = seen["block"].index_fill(1, torch.tensor([3, 9]), 0)
        target = original.o(seen["original"]) - original.o(seen["block"] - masked)
        best = torch.linalg.lstsq(masked, target, driver="gelsd").solution.T
        own = seen["original"].clone()
        with HessianCollector(block, [["o"]], config, {"o": original.o}):
            original.o(seen["original"])
            block.o(seen["block"])
        assert torch.equal(seen["original"], own)
        round_groups(block, [["o"]], hessians, replace(config, weight_bits=8), sequential=True)

        def error(weight):
            return ((masked @ weight.T - target).square().sum() / target.square().sum()).item()

        kept = block.o.weight.index_fill(1, torch.tensor([3, 9]), 0)
        assert torch.equal(block.o.weight[:, [3, 9]], original.o.weight[:, [3, 9]])
        assert error(kept) < 1.05 * error(best)
        assert error(kept) < 0.7 * error(original.o.weight.index_fill(1, torch.tensor([3, 9]), 0))


def test_blocks_run_again_without_the_cache_of_the_model():
    model, caches = _Model(2), []

    def run(m, batch):
        caches.append(_Cache())
        x, _ = m.blocks[0](batch["x"], scale=0.5, cache=caches[-1])
        m.blocks[1](x, 0.5, True, caches[-1])

    batches = [{"x": x[None]} for x in _inputs(2, 1)]
    round_blocks(model, ["blocks.0", "blocks.1"], GROUPS, batches, _config(), run=run)
    assert [cache.runs for cache in caches] == [2, 2]


@pytest.mark.parametrize("kind", ["cpu", "cuda"])
def test_blocks_on_another_device_one_at_a_time(kind):
    if kind == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    model, config = _Model(), _config()
    blocks = [f"blocks.{i}" for i in range(3)]
    batches = [{"x": x[None]} for x in _inputs(24, 1)]
    before = {k: (v.data_ptr(), v.clone()) for k, v in model.state_dict().items()}
    there = [{"x": batch["x"].to(kind)} for batch in batches]
    usual = round_blocks(copy.deepcopy(model).to(kind), blocks, GROUPS, there, config)
    runs = []
    for block in model.blocks:
        block.up.register_forward_hook(lambda *_: runs.append(1))
    codes = round_blocks(model, blocks, GROUPS, batches, config, device=kind)
    # Before the rounding only the first batch runs through the blocks: 3 runs. Then every batch
    # runs once for every group, once more through the original from the second one on, and once
    # to the next block.
    assert len(runs) == 3 + 3 * 24 * (4 + 3 + 1)
    assert codes.keys() == usual.keys()
    for name, rounded in codes.items():
        assert rounded.packed.device.type == rounded.row_norms.device.type == "cpu"
        assert torch.equal(rounded.packed, usual[name].packed.cpu())
        assert torch.equal(rounded.row_norms, usual[name].row_norms.cpu())
    for name, tensor in model.state_dict().items():
        place, values = before[name]
        assert tensor.data_ptr() == place and torch.equal(tensor, values)
    assert not any("forward" in vars(block) for block in model.blocks)


def test_the_original_must_run_first():
    block, config = _Block(), _config()
    hessians = HessianCollector(block, [["o"]], config, {"o": copy.deepcopy(block).o})
    with hessians, pytest.raises(RuntimeError, match="run the original"):
        block(_inputs(1, 1), scale=1.0)


def test_an_original_belongs_to_a_group():
    block, config = _Block(), _config()
    original = copy.deepcopy(block)
    with HessianCollector(block, [["q", "k"]], config, {"k": original.k}) as hessians:
        original(_inputs(1, 1), scale=1.0)
        block(_inputs(1, 1), scale=1.0)
    assert hessians.fits("q")
    with pytest.raises(ValueError, match="no group.*'up'"):
        HessianCollector(block, [["q", "k"]], config, {"up": original.up})


def test_blocks_get_the_widths_that_the_model_gets():
    # The default protection gives the outer blocks more bits.
    model, config = _Model(), _config(lowbit_boundary_protection=1)
    config = replace(config, module_bits={"blocks.1.o": 3})
    blocks = [f"blocks.{i}" for i in range(3)]
    batches = [{"x": _inputs(1, 1)}]
    codes = round_blocks(model, blocks, GROUPS, batches, config)
    quantize_model(model, config, quantization_device=None)
    load_rounded_codes(model, codes)
    assert codes["blocks.1.o"].bits == 3 and codes["blocks.1.q"].bits == 2
    assert codes["blocks.0.q"].bits > 2


def test_a_stage_with_two_widths_is_an_error_before_the_work():
    model, runs = _Model(), []
    for changes in ({"lowbit_interior_protection": True}, {"module_bits": {"blocks.2.k": 3}}):
        config = _config(**changes)
        groups = [["q", "k", "o"]] if "module_bits" not in changes else GROUPS
        with pytest.raises(ValueError, match="one group needs one width"):
            round_blocks(
                model,
                ["blocks.0", "blocks.1", "blocks.2"],
                groups,
                [{}],
                config,
                run=lambda m, b: runs.append(m),
            )
    assert not runs


def test_a_block_may_change_its_input():
    class InPlace(_Block):
        def forward(self, hidden_states, scale):
            output = super().forward(hidden_states, scale)
            hidden_states.zero_()
            return output

    torch.manual_seed(0)
    model, other = _Model(1), _Model(1)
    other.blocks[0] = InPlace()
    other.load_state_dict(model.state_dict())
    found = [
        round_blocks(m, ["blocks.0"], GROUPS, [{"x": _inputs(1, 1)}], _config())
        for m in (model, other)
    ]
    assert all(torch.equal(found[0][name].packed, found[1][name].packed) for name in found[0])


@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("blocks", [["blocks.1", "blocks.0"], ["blocks.0", "blocks.2"]])
def test_round_blocks_rejects_blocks_that_do_not_follow_each_other(blocks, device):
    model = _Model()
    with pytest.raises(ValueError, match="read the first output of the one before"):
        round_blocks(model, blocks, GROUPS, [{"x": _inputs(1, 1)}], _config(), device=device)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def test_round_blocks_checks_the_names_before_the_work():
    model, runs = _Model(), []
    for blocks, groups in ((["blocks.0", "blocks.9"], GROUPS), (["blocks.0"], [["q"], ["gate"]])):
        with pytest.raises(ValueError, match="does not quantize"):
            round_blocks(
                model, blocks, groups, [{}], _config(), run=lambda m, b: runs.append(m)
            )
    assert not runs and not any(m._forward_pre_hooks for m in model.modules())


def test_round_blocks_rejects_what_it_cannot_follow():
    model, config = _Model(), _config()
    batches = [{"x": _inputs(1, 1)}]
    with pytest.raises(ValueError, match="no batches"):
        round_blocks(model, ["blocks.0"], GROUPS, [], config)
    with pytest.raises(ValueError, match="once per batch"):
        # The second block runs twice.
        round_blocks(
            model,
            ["blocks.0", "blocks.1"],
            GROUPS,
            batches,
            config,
            run=lambda m, b: m.blocks[1](m(**b), scale=1.0),
        )
    with pytest.raises(ValueError, match="needs blocks"):
        round_blocks(model, [], GROUPS, batches, config)
