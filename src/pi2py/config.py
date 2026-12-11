"""pi2py configuration.

Two things live here:

- :class:`Pi2pyConfig` — runtime knobs from ``PI2PY_*`` env vars (node
  binary, sidecar location).
- :class:`FlowConfig` — parsed ``pi2py.toml``: flow-wide settings plus
  per-node :class:`NodeConfig` overrides (the ``[nodes.<Name>]`` sections).

Per-node config resolves once, where it enters: a ``provider = "<id>"``
reference is looked up in ``[providers.<id>]`` and stored as the full
provider dict, so an unknown id fails at load time, not mid-run.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = (
    "THINKING_LEVELS",
    "FlowConfig",
    "NodeConfig",
    "Pi2pyConfig",
    "ThinkingLevel",
    "load_flow_config",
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


@dataclass(frozen=True)
class NodeConfig:
    """Per-node overrides applied on top of the flow-wide ``PiDeps`` values.

    Every field is ``None`` = "not set here, fall through to the next
    layer". ``provider`` is the full provider dict (the shape pi's
    models.json uses); from ``pi2py.toml`` it is resolved from
    ``[providers.<id>]`` at load time.
    """

    provider: Mapping[str, object] | None = None
    model: str | None = None
    thinking_level: ThinkingLevel | None = None


@dataclass(frozen=True)
class FlowConfig:
    """Parsed ``pi2py.toml``: flow-wide settings plus per-node overrides."""

    name: str | None = None
    max_rounds: int | None = None
    session_dir: str | None = None
    nodes: dict[str, NodeConfig] = field(default_factory=dict)


def load_flow_config(path: str | Path) -> FlowConfig:
    """Read a ``pi2py.toml`` into a :class:`FlowConfig`.

    Unknown keys are ignored (forward compatibility); ``thinking_level``
    is validated against :data:`THINKING_LEVELS` and a ``provider``
    reference against ``[providers]`` — both reject with ``ValueError``.
    """
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    flow = raw.get("flow") or {}
    providers = {
        str(pid): _provider_entry(pid, entry)
        for pid, entry in (raw.get("providers") or {}).items()
        if isinstance(entry, dict)
    }
    nodes = {
        str(name): _node_config_from(section, providers, f"[nodes.{name}]")
        for name, section in (raw.get("nodes") or {}).items()
        if isinstance(section, dict)
    }
    return FlowConfig(
        name=flow.get("name"),
        max_rounds=flow.get("max_rounds"),
        session_dir=flow.get("session_dir"),
        nodes=nodes,
    )


def _provider_entry(pid: str, entry: dict[str, Any]) -> dict[str, Any]:
    """A ``[providers.<id>]`` section, with ``id`` filled from the name."""
    resolved = dict(entry)
    resolved.setdefault("id", pid)
    return resolved


def _node_config_from(
    section: dict[str, Any],
    providers: dict[str, dict[str, Any]],
    where: str,
) -> NodeConfig:
    provider = section.get("provider")
    if provider is not None:
        named = providers.get(str(provider))
        if named is None:
            raise ValueError(f"{where}: unknown provider {provider!r}")
        provider = named
    model = section.get("model")
    thinking = section.get("thinking_level", section.get("thinking"))
    if thinking is not None:
        thinking = _check_thinking(thinking, where)
    return NodeConfig(
        provider=provider,
        model=None if model is None else str(model),
        thinking_level=thinking,
    )


def _check_thinking(value: object, where: str) -> ThinkingLevel:
    value = str(value)
    if value not in THINKING_LEVELS:
        raise ValueError(
            f"{where}: invalid thinking_level {value!r}; expected one of {sorted(THINKING_LEVELS)}"
        )
    return cast("ThinkingLevel", value)
