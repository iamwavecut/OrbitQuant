import atexit
import os
import shutil
import tempfile

import pytest

import orbitquant.kernels.dispatch as _dispatch_module
from orbitquant.kernels import provision


def _directory_of_this_run(prefix: str) -> str:
    path = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


if "ORBITQUANT_KERNELS_CACHE" not in os.environ:
    # The suite tests the libraries that `orbitquant kernels-install` compiled from these sources,
    # but must not change the user's cache.
    _compiled = provision.cache_directory()
    if _compiled is not None and _compiled.is_dir():
        os.environ.setdefault("ORBITQUANT_NATIVE_DIR", str(_compiled))
    os.environ["ORBITQUANT_KERNELS_CACHE"] = _directory_of_this_run("orbitquant-test-kernels-")

# Conversions that a test interrupts must not end up in the user's cache.
os.environ["ORBITQUANT_CONVERSION_DIR"] = _directory_of_this_run("orbitquant-test-conversions-")


@pytest.fixture(autouse=True)
def _clear_backend_availability_cache():
    """Backend availability is memoized per process; tests monkeypatch the
    underlying probes, so reset the cache around every test."""
    _dispatch_module.clear_backend_availability_cache()
    yield
    _dispatch_module.clear_backend_availability_cache()
