"""pi2py configuration.

Runtime knobs come from ``PI2PY_*`` env vars (:class:`Pi2pyConfig`); the
thinking-level whitelist shared by the facades lives here too.
"""

from __future__ import annotations

from pathlib import Path  # noqa: TC003 - pydantic needs it at runtime
from typing import Literal, get_args

from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = (
    "THINKING_LEVELS",
    "Pi2pyConfig",
    "ThinkingLevel",
)

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
"""How hard the model is allowed to think; mapped to each provider's levels."""

THINKING_LEVELS = frozenset(get_args(ThinkingLevel))
"""Values ``thinking_level`` accepts — exactly what the agent runtime accepts."""


class Pi2pyConfig(BaseSettings):
    """Runtime configuration; every field maps to $PI2PY_<FIELD>.

    Constructed at read time rather than as a module singleton so env
    changes after import (e.g. test fixtures) are honored.
    """

    model_config = SettingsConfigDict(env_prefix="PI2PY_")

    node: str | None = None
    sidecar_dir: Path | None = None
