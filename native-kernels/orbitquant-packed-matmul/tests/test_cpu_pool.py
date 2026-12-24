from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys

import pytest

from orbitquant.kernels.native_ops import supports_device

# A pool that loses a job waits for ever, so every check runs in a process with a deadline.
SCRIPT = """
import multiprocessing, sys, threading, torch
from orbitquant.kernels.native_ops import stq_decode_cpu

torch.manual_seed(1)
packed = torch.randint(0, 256, (512 * 512 // 2,), dtype=torch.uint8)
scales = torch.rand(512)
expected = stq_decode_cpu(packed, scales, 512, 512, 4)


def work():
    for _ in range(200):
        assert torch.equal(stq_decode_cpu(packed, scales, 512, 512, 4), expected)


if sys.argv[1] == "threads":
    results = []
    threads = [threading.Thread(target=lambda: results.append(work())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == len(threads)
else:
    child = multiprocessing.get_context("fork").Process(target=work)
    child.start()
    child.join()
    assert child.exitcode == 0
"""


@pytest.mark.kernels_ci
@pytest.mark.parametrize("callers", ["threads", "fork"])
def test_the_pool_serves_threads_that_call_together_and_forked_processes(callers):
    if not supports_device("cpu"):
        pytest.skip("CPU kernel required")
    if callers == "fork" and (
        sys.platform != "linux" or "fork" not in multiprocessing.get_all_start_methods()
    ):
        pytest.skip("fork is the usual start method on Linux only")
    command = [sys.executable, "-c", SCRIPT, callers]
    environment = {**os.environ, "ORBITQUANT_CPU_THREADS": "4"}
    subprocess.run(command, check=True, timeout=120, env=environment)
