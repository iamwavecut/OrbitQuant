"""Weights quantized on every GPU of the machine at once."""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from queue import SimpleQueue
from typing import TypeVar

import torch

from orbitquant.trellis import stq_encoder

logger = logging.getLogger("orbitquant")

Item = TypeVar("Item")
Result = TypeVar("Result")

# What another GPU must have free to take part: other programs may use it.
_FREE_BYTES = 2_000_000_000


def _one_of_several_processes() -> bool:
    """Each process of a distributed launch has its own GPU."""
    distributed = torch.distributed
    if distributed.is_available() and distributed.is_initialized():
        return distributed.get_world_size() > 1
    return os.environ.get("WORLD_SIZE", "1") != "1"


def quantization_devices(
    device: torch.device | None, *, every_gpu: bool
) -> list[torch.device | None]:
    """The devices that quantize the weights of a model whose quantization device is ``device``.

    With ``every_gpu`` a CUDA device without an index stands for all GPUs that have memory free and
    run the search of the first one.
    """
    if not every_gpu or device is None or device.type != "cuda" or device.index is not None:
        return [device]
    count, current = torch.cuda.device_count(), torch.cuda.current_device()
    if count == 1 or _one_of_several_processes():
        return [device]
    first = torch.device("cuda", current)
    devices = [first]
    for index in range(count):
        other = torch.device("cuda", index)
        try:
            if (
                index != current
                and torch.cuda.mem_get_info(other)[0] >= _FREE_BYTES
                and stq_encoder(other) == stq_encoder(first)
            ):
                devices.append(other)
        except RuntimeError:  # No memory even for the context.
            continue
    return devices


def map_in_order(
    function: Callable[[Item, torch.device | None], Result],
    items: Iterable[Item],
    devices: list[torch.device | None],
) -> Iterator[tuple[Item, Result]]:
    """``(item, function(item, device))`` for every item, in order. Each device has its thread.

    A GPU that runs out of memory, because another program filled it, leaves its item to the others.
    """
    if len(devices) == 1:
        for item in items:
            yield item, function(item, devices[0])
        return
    free: SimpleQueue[torch.device | None] = SimpleQueue()
    for device in devices:
        free.put(device)

    in_use = len(devices)
    lock = threading.Lock()

    def retire(device: torch.device | None) -> bool:
        nonlocal in_use
        with lock:
            if in_use == 1:
                return False
            in_use -= 1
        logger.warning("%s ran out of memory; the other GPUs quantize the rest", device)
        return True

    def run(item: Item) -> Result:
        while True:
            device = free.get()
            try:
                result = function(item, device)
            except BaseException as error:
                if isinstance(error, torch.OutOfMemoryError) and retire(device):
                    continue
                free.put(device)
                raise
            free.put(device)
            return result

    items = iter(items)
    pool = ThreadPoolExecutor(len(devices), thread_name_prefix="orbitquant")
    try:
        # The results that wait for a slow item stay in memory, so there is a limit.
        first = islice(items, 4 * len(devices))
        pending = deque([(item, pool.submit(run, item)) for item in first])
        while pending:
            item, future = pending.popleft()
            result = future.result()
            pending.extend((new, pool.submit(run, new)) for new in islice(items, 1))
            yield item, result
    finally:
        pool.shutdown(cancel_futures=True)
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()  # Nothing else in this process may need the other GPUs.


__all__ = ["map_in_order", "quantization_devices"]
