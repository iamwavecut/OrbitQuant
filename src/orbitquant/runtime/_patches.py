"""Reversible instance-level patches for the VAE runtime helpers."""

from __future__ import annotations

import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_MISSING = object()
_CACHE = "_orbitquant_vae_cache"
_PREVIOUS = "_orbitquant_previous_forward"


def previous_forward(module):
    """The forward that ``Installation.patch_forward`` replaced."""
    return module.__dict__[_PREVIOUS]


@dataclass
class Installation:
    """What a runtime helper replaced; ``restore()`` undoes it.

    ``counts`` maps each replacement kind to the number of modules it applies to. Restoration
    skips attributes that were replaced again after installation, and drops the cached INT8
    weights.
    """

    counts: dict[str, int] = field(default_factory=dict)
    _entries: list[tuple[Any, str, Any, Any]] = field(default_factory=list, repr=False)
    _undo: list[Callable[[], None]] = field(default_factory=list, repr=False)
    _owner: Any = field(default=None, repr=False)
    _marker: str = field(default="", repr=False)

    def set(self, owner, name: str, value, kind: str | None = None) -> None:
        present = name in owner.__dict__ or name in getattr(owner, "_modules", {})
        original = getattr(owner, name) if present else _MISSING
        setattr(owner, name, value)
        self._entries.append((owner, name, original, value))
        if kind is not None:
            self.count(kind)

    def patch_forward(self, module, fn, kind: str) -> None:
        """Replace ``module.forward`` with ``fn`` bound to the module; ``previous_forward(module)``
        returns the forward it replaced (an instance-level replacement or the class method)."""
        self.set(module, _PREVIOUS, module.forward)
        self.set(module, "forward", types.MethodType(fn, module), kind)

    def count(self, kind: str, n: int = 1) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + n

    def on_restore(self, fn: Callable[[], None]) -> None:
        self._undo.append(fn)

    def restore(self) -> None:
        for fn in reversed(self._undo):
            fn()
        self._undo.clear()
        for owner, name, original, value in reversed(self._entries):
            if getattr(owner, name, None) is not value:
                continue
            if original is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
        self._entries.clear()
        if self._owner is None:
            return
        for module in self._owner.modules():
            module.__dict__.pop(_CACHE, None)
        if getattr(self._owner, self._marker, None) is self:
            delattr(self._owner, self._marker)


def begin(root, marker: str) -> Installation:
    """A new installation for ``root``; raises if one with the same marker is still installed."""
    if getattr(root, marker, None) is not None:
        raise RuntimeError("the runtime helper is already installed; restore it first")
    installation = Installation(_owner=root, _marker=marker)
    object.__setattr__(root, marker, installation)
    return installation


def cached(owner, device, build):
    """A per-module value built by ``build()`` for ``device``, rebuilt when the module moves."""
    entry = owner.__dict__.get(_CACHE)
    if entry is None or entry[0] != device:
        entry = (device, build())
        owner.__dict__[_CACHE] = entry
    return entry[1]
