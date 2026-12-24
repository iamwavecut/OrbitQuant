"""Puts compiled native libraries into a platform wheel.

``ORBITQUANT_WHEEL_LIBRARIES`` names a directory with the libraries of one platform and
``ORBITQUANT_WHEEL_PLATFORM`` its wheel tag, such as ``macosx_12_0_arm64``. Without them the wheel
is pure Python.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class NativeLibrariesHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        directory = os.environ.get("ORBITQUANT_WHEEL_LIBRARIES")
        if version == "editable" or not directory:
            return
        libraries = sorted(
            path for path in Path(directory).iterdir() if path.suffix in {".so", ".dylib", ".dll"}
        )
        if not libraries:
            raise RuntimeError(f"no native libraries in {directory}")
        for library in libraries:
            build_data["force_include"][str(library)] = f"orbitquant/_native/{library.name}"
        # The libraries use neither the Python API nor a particular PyTorch version.
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{os.environ['ORBITQUANT_WHEEL_PLATFORM']}"
