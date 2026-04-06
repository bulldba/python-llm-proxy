"""Global dialect registry."""

from __future__ import annotations

from .dialect import Dialect

_dialects: dict[str, Dialect] = {}


def register(d: Dialect) -> None:
    _dialects[d.name()] = d


def get(name: str) -> Dialect:
    d = _dialects.get(name)
    if d is None:
        registered = sorted(_dialects.keys())
        raise ValueError(f"unknown dialect {name!r} (registered: {registered})")
    return d
