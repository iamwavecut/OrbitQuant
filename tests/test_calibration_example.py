"""The example without a model: arguments, prompts and the measure."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "calibration_example", Path(__file__).parents[1] / "examples/calibrate_language_model.py"
)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_arguments_and_prompts(tmp_path):
    with pytest.raises(SystemExit):
        example.parse_args(["model", "out", "--held-out", "0"])
    path = tmp_path / "prompts.txt"
    path.write_text("one\n\n two \nthree\n")
    assert example.read_prompts(path, 2) == ["one", "two"]
    with pytest.raises(SystemExit, match="3 found"):
        example.read_prompts(path, 4)


def test_judge_measures_the_answers_only():
    logits = torch.randn(1, 9, 5, generator=torch.Generator().manual_seed(0))

    def model(change):
        def run(input_ids, use_cache):
            assert input_ids.shape == (1, 9) and not use_cache
            return SimpleNamespace(logits=logits + change)

        return run

    rows, prompt = [(torch.arange(9), 4)], torch.zeros(1, 9, 5)
    reference = list(example.log_probabilities(model(0), rows))
    assert reference[0].shape == (5, 5)  # the predictions of the five tokens of the answer
    prompt[0, :3, 0] = 7  # a change before the last token of the prompt does not count
    divergence, same = example.judge(model(prompt), rows, reference)
    assert divergence.item() == pytest.approx(0, abs=1e-5) and same == 1
    prompt[0, 5, 0] = 7
    divergence, _ = example.judge(model(prompt), rows, reference)
    p, q = logits[0, 5].log_softmax(-1), (logits[0, 5] + prompt[0, 5]).log_softmax(-1)
    assert divergence.item() == pytest.approx((p.exp() * (p - q)).sum().item(), abs=1e-5)
