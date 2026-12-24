import io
import sys

import pytest

from orbitquant.progress import quantization_progress


class _Log:
    """A stream of a program that replaces stderr with its logger."""

    def write(self, text):
        return len(text)

    def flush(self):
        pass


def _closed():
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.mark.parametrize("stream", [_Log(), _closed(), None])
def test_the_bar_accepts_every_stderr(monkeypatch, stream):
    monkeypatch.setattr(sys, "stderr", stream)
    with quantization_progress(10, "cpu") as bar:
        bar.update(10)


@pytest.mark.parametrize("variable", [None, "TQDM_DISABLE"])
def test_an_environment_variable_hides_the_bar(monkeypatch, variable):
    monkeypatch.delenv("TQDM_DISABLE", raising=False)
    if variable:
        monkeypatch.setenv(variable, "1")
    with quantization_progress(10, "cpu") as bar:
        assert bar.disable == bool(variable)
