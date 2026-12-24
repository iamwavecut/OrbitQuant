#!/usr/bin/env python3
"""Checks the native libraries of an installed platform wheel. Run it outside the repository."""

from __future__ import annotations

import json
import sys

import torch

from orbitquant.kernels import native_ops, provision


def main() -> None:
    status = provision.provision_status()
    print(json.dumps(status, indent=2))
    # The CUDA library must be there even if this PyTorch has no CUDA to load it.
    shipped = ["cpu"] if sys.platform == "darwin" else ["cpu", "cuda"]
    loaded = []
    for backend in shipped:
        library = provision.find_library(backend)
        if library is None or library.parent.name != "_native":
            raise SystemExit(f"the wheel has no {backend} library")
        if b"VCRUNTIME140D.dll" in library.read_bytes():
            raise SystemExit(f"{library} is a debug build, which needs Visual Studio to load")
        if backend == "cuda" and torch.version.cuda is None:
            continue
        # Loading needs no GPU, so a CPU runner checks the CUDA library as well.
        if native_ops._library_ops(backend) is None:
            raise SystemExit(provision.library_detail(backend))
        loaded.append(backend)
    weight = torch.randn(64, 128)
    packed = native_ops.stq_encode_cpu(weight, 4)
    decoded = native_ops.stq_decode_cpu(packed, torch.ones(64), 64, 128, 4)
    if (decoded - weight).pow(2).mean() > 0.01:
        raise SystemExit("the CPU library returned wrong weights")
    print("installed-wheel-ok", torch.__version__, "loaded:", *loaded)


if __name__ == "__main__":
    main()
