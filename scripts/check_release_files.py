#!/usr/bin/env python3
"""Checks that PyPI has no other files of the version in dist/.

PyPI cannot replace a file, and its upload skips the names it already has. A release that was
uploaded in part may therefore continue only with the same files.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def foreign_files(directory: Path, published: dict[str, str]) -> list[str]:
    """The published names whose SHA-256 is not that of the same file in ``directory``."""
    ours = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()
    }
    return sorted(name for name, digest in published.items() if ours.get(name) != digest)


def published_files(version: str) -> dict[str, str]:
    url = f"https://pypi.org/pypi/orbitquant/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            files = json.load(response)["urls"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise
    return {file["filename"]: file["digests"]["sha256"] for file in files}


def main() -> None:
    version, directory = sys.argv[1], Path(sys.argv[2])
    foreign = foreign_files(directory, published_files(version))
    if foreign:
        raise SystemExit(f"PyPI already has other files of {version}: {', '.join(foreign)}")
    print(f"release-files-ok {version}")


if __name__ == "__main__":
    main()
