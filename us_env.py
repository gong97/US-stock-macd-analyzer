"""Numeric settings from the environment, read without failing at import.

A module-level ``int(os.environ.get(...))`` turns one mistyped variable into an
ImportError with no context, taking the whole report down with it. These
helpers log what was wrong and fall back to the default instead.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def env_int(name: str, default: int) -> int:
    """``int`` of environment variable *name*; *default* when unset, blank or not an integer."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; using the default %d", name, raw, default)
        return default
