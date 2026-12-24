import os
import tempfile

import pytest

import orbitquant.kernels.dispatch as _dispatch_module

# The suite must neither read nor change the libraries in the user's cache.
os.environ.setdefault(
    "ORBITQUANT_KERNELS_CACHE", tempfile.mkdtemp(prefix="orbitquant-test-kernels-")
)


@pytest.fixture(autouse=True)
def _clear_backend_availability_cache():
    """Backend availability is memoized per process; tests monkeypatch the
    underlying probes, so reset the cache around every test."""
    _dispatch_module.clear_backend_availability_cache()
    yield
    _dispatch_module.clear_backend_availability_cache()
