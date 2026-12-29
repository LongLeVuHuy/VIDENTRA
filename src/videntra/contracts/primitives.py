"""Low-level validation primitives shared across contract modules."""
from __future__ import annotations

import math

__all__ = ["ContractError", "require", "finite"]


class ContractError(ValueError):
    """Raised when a VIDENTRA contract record violates schema or invariants."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def finite(value) -> None:
    if isinstance(value, float):
        require(math.isfinite(value), "Non-finite numeric value")
    elif isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, list):
        for child in value:
            finite(child)
