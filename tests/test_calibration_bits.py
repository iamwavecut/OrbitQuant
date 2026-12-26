import itertools
from dataclasses import replace

import pytest
import torch

from orbitquant.artifacts import load_orbitquant_artifact, save_orbitquant_artifact
from orbitquant.calibration import expected_error, measure_sensitivity, plan_bits
from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import HessianCollector, load_rounded_codes, round_groups
from orbitquant.modeling import quantize_model


def test_plan_is_the_best_of_all_plans():
    generator = torch.Generator().manual_seed(0)
    for trial in range(5):
        cost = {str(i): v for i, v in enumerate(torch.rand(6, generator=generator).pow(3).tolist())}
        sizes = dict.fromkeys(cost, 100)
        plan = plan_bits(cost, sizes, mean_bits=2.5)
        assert sum(plan.values()) <= 2.5 * len(cost)
        best = min(
            expected_error(cost, dict(zip(cost, bits, strict=True)))
            for bits in itertools.product((2, 3, 4), repeat=len(cost))
            if sum(bits) <= 2.5 * len(cost)
        )
        assert expected_error(cost, plan) == pytest.approx(best), trial


@pytest.mark.parametrize("share", [0.0, 0.2, 0.5])
def test_plan_with_a_limit_on_the_smallest_width_is_the_best_of_its_kind(share):
    generator = torch.Generator().manual_seed(3)
    for trial in range(5):
        cost = {str(i): v for i, v in enumerate(torch.rand(6, generator=generator).pow(4).tolist())}
        plan = plan_bits(cost, dict.fromkeys(cost, 100), mean_bits=3, lowest_share=share)
        allowed = [
            bits
            for bits in itertools.product((2, 3, 4), repeat=len(cost))
            if sum(bits) <= 3 * len(cost) and bits.count(2) <= share * len(cost)
        ]
        assert tuple(plan.values()) in allowed, trial
        best = min(expected_error(cost, dict(zip(cost, bits, strict=True))) for bits in allowed)
        assert expected_error(cost, plan) == pytest.approx(best), trial


def test_plan_counts_the_size_of_a_projection():
    # The same harm in a tenth of the weights: the bits go to the small one.
    plan = plan_bits({"large": 1.0, "small": 1.0}, {"large": 1000, "small": 100}, mean_bits=2.2)
    assert plan == {"large": 2, "small": 4}


def test_plan_gives_a_group_one_width():
    cost = {"q": 5.0, "k": 0.0, "v": 0.0, "o": 1.0}
    plan = plan_bits(cost, dict.fromkeys(cost, 10), mean_bits=3, groups=[["q", "k", "v"]])
    assert plan["q"] == plan["k"] == plan["v"]
    assert sum(plan.values()) <= 12


def test_plan_finds_a_smaller_projection_for_the_limit():
    # The more useful step costs too much for the budget.
    plan = plan_bits({"a": 100.0, "b": 1.0}, {"a": 90, "b": 60}, mean_bits=2.4, lowest_share=0.6)
    assert plan == {"a": 2, "b": 3}


def test_plan_with_fractional_widths():
    cost = {"a": 100.0, "b": 1.0, "c": 0.01}
    plan = plan_bits(cost, dict.fromkeys(cost, 10), mean_bits=2, widths=(1.5, 1.75, 2, 2.5, 3))
    assert plan == {"a": 3, "b": 1.5, "c": 1.5}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mean_bits": 1.5}, "below the smallest width"),
        ({"sizes": {"a": 1}}, "different projections"),
        ({"groups": [["a"], ["a", "b"]]}, "repeat"),
        ({"cost": {"a": float("nan"), "b": 1.0}}, "negative"),
        ({"error": {2: 0.1, 3: 0.09, 4: 0.01}}, "more slowly"),
        ({"lowest_share": 0.4}, "found for lowest_share"),
        ({"lowest_share": 1.5}, "between 0 and 1"),
    ],
)
def test_plan_rejects_bad_input(change, message):
    options = {"cost": {"a": 1.0, "b": 1.0}, "sizes": {"a": 1, "b": 1}, "mean_bits": 2.5} | change
    cost, sizes = options.pop("cost"), options.pop("sizes")
    with pytest.raises(ValueError, match=message):
        plan_bits(cost, sizes, **options)


class _Net(torch.nn.Module):
    def __init__(self, pool=False):
        super().__init__()
        self.pool = pool
        self.first = torch.nn.Linear(32, 48, bias=False)
        self.quiet = torch.nn.Linear(32, 48, bias=False)
        self.last = torch.nn.Linear(48, 20, bias=False)

    def forward(self, x):
        hidden = torch.tanh(self.first(x)) + 0.05 * self.quiet(x)
        return self.last(hidden.mean(1) if self.pool else hidden)


def test_sensitivity_predicts_the_divergence_of_a_random_error():
    torch.manual_seed(0)
    net, x = _Net(), torch.randn(4096, 32)
    _check_the_divergence(net, x, 16)


def test_sensitivity_adds_up_the_errors_of_one_text():
    # The output reads the mean of all tokens, and these have a part in common: their errors do not
    # cancel. The sum over single tokens would be a small part of the divergence.
    torch.manual_seed(0)
    net, x = _Net(pool=True), torch.randn(1024, 1, 32) + 0.5 * torch.randn(1024, 24, 32)
    _check_the_divergence(net, x, 4)


def _check_the_divergence(net, x, size):
    names = ["first", "quiet", "last"]
    before = [p.clone() for p in net.parameters()]
    net.eval().last.train()
    harm = measure_sensitivity(net, names, [{"x": part} for part in x.split(size)])
    assert net.last.training and not net.training and not net.first.training
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))
    assert all(p.requires_grad and p.grad is None for p in net.parameters())
    assert harm["quiet"] < harm["first"] / 50

    log_p, level = net(x).log_softmax(-1), 1e-3
    for name in names:
        weight, found = net.get_submodule(name).weight, []
        source = weight.detach().clone()
        for _ in range(16):
            scale = (level * source.square().mean(1, keepdim=True)).sqrt()
            weight.data = source + torch.randn_like(source) * scale
            found.append((log_p.exp() * (log_p - net(x).log_softmax(-1))).sum().item())
        weight.data = source
        expected = level * harm[name] * len(x) / size
        assert sum(found) / len(found) == pytest.approx(expected, rel=0.2), name


def test_sensitivity_takes_another_score_and_leads_to_a_better_plan():
    torch.manual_seed(1)
    net, x = _Net(), torch.randn(512, 32)
    names = ["first", "quiet", "last"]

    def score(output, generator):
        return (output * torch.randn(output.shape, generator=generator)).sum()

    harm = measure_sensitivity(net, names, [{"x": x}], score=score)
    sizes = {name: net.get_submodule(name).weight.numel() for name in names}
    plan = plan_bits(harm, sizes, mean_bits=3)
    assert plan["quiet"] == 2
    assert expected_error(harm, plan) < expected_error(harm, dict.fromkeys(names, 3))


def test_planned_widths_reach_the_rounded_and_the_saved_model(tmp_path):
    torch.manual_seed(2)
    model = _Net()
    plan = {"first": 4, "quiet": 2, "last": 3}
    config = OrbitQuantConfig(
        weight_bits=2,
        activation_bits=8,
        target_policy="universal",
        weight_quantizer="lloyd_max",
        module_bits=plan,
    )
    assert OrbitQuantConfig.from_dict(config.to_dict()) == config
    assert "module_bits" not in OrbitQuantConfig().to_dict()
    with HessianCollector(model, [[name] for name in plan], config) as hessians:
        model(torch.randn(256, 32))
    codes = round_groups(model, [[name] for name in plan], hessians, config)
    assert {name: rounded.bits for name, rounded in codes.items()} == plan
    summary = quantize_model(model, config)
    load_rounded_codes(model, codes)
    save_orbitquant_artifact(
        model,
        tmp_path,
        config=config,
        source_model_id="example/model",
        source_revision="abc123",
        source_license="apache-2.0",
        summary=summary,
    )
    loaded = _Net()
    load_orbitquant_artifact(loaded, tmp_path)
    assert {name: loaded.get_submodule(name).weight_bits for name in plan} == plan
    x = torch.randn(8, 32)
    assert torch.equal(loaded(x), model(x))


def test_a_width_for_an_unknown_projection_is_an_error():
    with pytest.raises(ValueError, match="does not quantize"):
        quantize_model(_Net(), OrbitQuantConfig(target_policy="universal", module_bits={"x": 2}))
    with pytest.raises(ValueError, match="module_bits"):
        OrbitQuantConfig(module_bits={"first": 9})


def test_a_fractional_width_needs_whole_tiles_before_the_work():
    model = torch.nn.Sequential(torch.nn.Linear(32, 48), torch.nn.Linear(48, 24))
    config = OrbitQuantConfig(target_policy="universal", module_bits={"0": 1.75, "1": 2.5})
    with pytest.raises(ValueError, match="^1 has 48 inputs and 24 outputs"):
        quantize_model(model, config)
    assert type(model[0]) is torch.nn.Linear
    quantize_model(model, replace(config, module_bits={"0": 1.75, "1": 2}))
    assert [layer.weight_bits for layer in model] == [1.75, 2]


def test_sensitivity_without_batches_or_logits():
    net = _Net()
    with pytest.raises(ValueError, match="no batches"):
        measure_sensitivity(net, ["first"], [])
    with pytest.raises(TypeError, match="score"):
        measure_sensitivity(_Tuple(), ["inner"], [{"x": torch.ones(1, 32)}])


class _Tuple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = torch.nn.Linear(32, 4)

    def forward(self, x):
        return (self.inner(x),)
