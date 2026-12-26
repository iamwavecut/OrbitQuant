"""Calibrated rounding of a stack of blocks in the order in which the model runs them."""

from __future__ import annotations

import contextlib
import copy
import itertools
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

from orbitquant.config import OrbitQuantConfig
from orbitquant.gptq import HessianCollector, RoundedCodes, round_groups
from orbitquant.modeling import classify_linear_modules_for_quantization

__all__ = ["round_blocks"]


def round_blocks(
    model: nn.Module,
    blocks: Sequence[str],
    groups: Sequence[Sequence[str]],
    batches: Iterable[Any],
    config: OrbitQuantConfig,
    *,
    fit: bool = True,
    run: Callable[[nn.Module, Any], Any] | None = None,
    device: str | torch.device | None = None,
    **options: Any,
) -> dict[str, RoundedCodes]:
    """GPTQ codes of every projection of ``groups`` in ``blocks``, for ``load_rounded_codes``.

    ``blocks`` are the names of the blocks in the order of the model, ``groups`` the projections
    inside one block in the order in which it runs them; projections of one group read the same
    input. Every group is calibrated on what the already rounded projections before it produce.

    With ``fit`` a projection is fitted to the output of the original block for the same input of
    the block, so it also makes up for a part of the errors of the projections before it.

    ``batches`` are the calibration inputs without padding, ``run`` calls the model on one of them
    (``model(**batch)``). A block must pass on one tensor, the first of its output, as the blocks of
    language models do. ``options`` go to ``round_groups``. The weights are the same afterwards.

    The experts of a mixture-of-experts layer need ``fit=False``: behind rounded projections the
    router gives them other tokens than their originals got.

    Without ``device`` the model must fit on its own device with the hidden states of all batches.
    With it the model, the hidden states and the codes stay where the model is, for example in the
    memory of the host, and ``device`` holds one block, one batch and the work tensors at a time.
    Then only the first batch runs through the original blocks before the rounding: their arguments
    beside the first one must not depend on the values in it."""
    if not blocks or not groups:
        raise ValueError("round_blocks needs blocks and groups")
    decisions = classify_linear_modules_for_quantization(model, config)
    widths = {}
    for name in (f"{block}.{member}" for block in blocks for group in groups for member in group):
        if name not in decisions or decisions[name].action != "orbitquant":
            raise ValueError(f"the configuration does not quantize {name}")
        widths[name] = decisions[name].weight_bits or config.weight_bits
    for block, group in itertools.product(blocks, groups):
        found = {name: widths[name] for name in (f"{block}.{member}" for member in group)}
        if len(set(found.values())) > 1:
            raise ValueError(
                f"one group needs one width, the configuration gives {found}: split the group, or "
                "change module_bits or the low-bit protection"
            )
    hidden, calls = _record(model, blocks, batches, run, device)
    codes: dict[str, RoundedCodes] = {}
    home = hidden[0].device
    with torch.no_grad():
        for number, name in enumerate(blocks):
            block = model.get_submodule(name)
            original = copy.deepcopy(block)
            inputs = list(zip(hidden, calls[number], strict=True))
            calls[number] = []
            with _placed(original, device), _placed(block, device):
                for place, members in enumerate(groups):
                    names = [f"{name}.{member}" for member in members]
                    originals = None
                    if fit and place:  # nothing before the first group is rounded
                        originals = {names[0]: original.get_submodule(members[0])}
                    with HessianCollector(model, [names], config, originals) as hessians:
                        for state, call in inputs:
                            state, call = _to(device, (state, call))
                            if originals:
                                _forward(original, state, call)
                            _forward(block, state, call)
                    found = round_groups(
                        model,
                        [names],
                        hessians,
                        config,
                        module_bits=widths,
                        sequential=True,
                        **options,
                    )
                    if device is not None:
                        for rounded in found.values():
                            rounded.packed = rounded.packed.to(home)
                            rounded.row_norms = rounded.row_norms.to(home)
                    codes |= found
                for i, (state, call) in enumerate(inputs):
                    output = _forward(block, *_to(device, (state, call)))
                    hidden[i] = output if device is None else output.to(home)
    return codes


@contextlib.contextmanager
def _placed(module, device):
    """``module`` on ``device``, or where it is. Afterwards it has its tensors of before again."""
    kept = [(tensor, tensor.data) for tensor in (*module.parameters(), *module.buffers())]
    try:
        for tensor, data in kept:
            tensor.data = _to(device, data)
        yield
    finally:
        for tensor, data in kept:
            tensor.data = data


def _to(device, value):
    if device is None:
        return value
    return tree_map_only(torch.Tensor, lambda tensor: tensor.to(device), value)


def _is_cache(value):
    """Whether this is a key-value cache, which would grow with every run of a block. Its argument
    has different names in different models and versions of Transformers."""
    return hasattr(value, "get_seq_length")


def _forward(block, state, call):
    args, kwargs = call
    return _first(block(state.clone(), *args, **kwargs))  # a block may change its input


def _first(output):
    return output if isinstance(output, torch.Tensor) else output[0]


@contextlib.contextmanager
def _passed_over(blocks, device):
    """Every block runs on ``device`` for the first batch. For the others it returns its input in
    the form of that first output, so that the model calls all blocks without running them."""

    def pass_over(block, forward):
        form = None

        def call(*args, **kwargs):
            nonlocal form
            state = args[0] if args else kwargs["hidden_states"]
            if form is None:
                with _placed(block, device):
                    args, kwargs = _to(device, (args, kwargs))
                    form = _to(state.device, forward(*args, **kwargs))
                return form
            return state if isinstance(form, torch.Tensor) else (state, *form[1:])

        return call

    own = [vars(block).get("forward") for block in blocks]
    try:
        for block in blocks:
            block.forward = pass_over(block, block.forward)
        yield
    finally:
        for block, forward in zip(blocks, own, strict=True):
            del block.forward
            if forward is not None:
                block.forward = forward


def _record(model, blocks, batches, run, device):
    """The input of the first block for every batch, and the other arguments of every block."""
    modules = [model.get_submodule(name) for name in blocks]
    hidden: list[torch.Tensor] = []
    calls: list[list[tuple[tuple, dict]]] = [[] for _ in blocks]
    passed = (None, None)  # the last block that ran and its first output
    problem = "every block must run once per batch and read the first output of the one before it"

    def leave(number):
        def remember(_module, _args, output):
            nonlocal passed
            passed = number, _first(output)

        return remember

    def enter(number):
        def remember(_module, args, kwargs):
            args = tuple(None if _is_cache(value) else value for value in args)
            kwargs = {k: None if _is_cache(value) else value for k, value in kwargs.items()}
            if "use_cache" in kwargs:
                kwargs["use_cache"] = False
            state = args[0] if args else kwargs.pop("hidden_states", None)
            if not isinstance(state, torch.Tensor):
                raise TypeError(f"{blocks[number]}: the first argument must be a tensor")
            if number == 0:
                hidden.append(state.clone())
            elif passed[0] != number - 1 or passed[1] is not state:
                raise ValueError(f"{blocks[number]}: {problem}")
            calls[number].append((args[1:], kwargs))

        return remember

    handles = []
    for number, module in enumerate(modules):
        handles.append(module.register_forward_pre_hook(enter(number), with_kwargs=True))
        handles.append(module.register_forward_hook(leave(number)))
    skipped = contextlib.nullcontext() if device is None else _passed_over(modules, device)
    try:
        with torch.no_grad(), skipped:
            for batch in batches:
                model(**batch) if run is None else run(model, batch)
    finally:
        for handle in handles:
            handle.remove()
    if not hidden:
        raise ValueError("no batches")
    if any(len(call) != len(hidden) for call in calls):
        raise ValueError(problem)
    return hidden, calls
