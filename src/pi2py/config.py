"""pi2py configuration.

Two layers live here:

- :class:`Pi2pyConfig` — runtime knobs from ``PI2PY_*`` env vars (node
  binary, sidecar location).
- The *flow config* — ``pi2py.toml`` plus CLI ``--set`` overrides, resolved
  into a per-node :class:`EffectiveStepConfig` (provider/model/thinking
  level). Three layers, low to high:

  1. ``[defaults]`` in ``pi2py.toml`` (or the ``PiDeps`` values),
  2. ``[nodes.<NodeName>]`` per-node section,
  3. ``--set Node.field=value`` runtime overrides.

No secret ever lands in the resolved config: providers carry the credentials
and :class:`EffectiveStepConfig` only names them.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = (
    "DEFAULT_THINKING_LEVELS",
    "EffectiveStepConfig",
    "FlowConfig",
    "NodeConfig",
    "Pi2pyConfig",
    "load_flow_config",
    "parse_runtime_overrides",
    "resolve_node_config",
)

THINKING_LEVELS = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max", "default"}
)
"""Values a config may set ``thinking``/``thinking_level`` to.

``default`` means "defer to the runtime default" — it is accepted so a
``--set`` override can explicitly restore the default.
"""

DEFAULT_THINKING_LEVELS = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max"}
)
"""Values the agent runtime itself accepts (``default`` is a config-only alias)."""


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
    """Per-node layer-2 settings from ``[nodes.<Name>]``.

    ``model`` may be a bare model id or a ``provider_id/model_id`` shorthand;
    ``provider`` names a provider registered in the shared provider map.
    """

    provider: str | None = None
    model: str | None = None
    thinking_level: str | None = None
    skills: tuple[str, ...] = ()
    mcp_servers: tuple[str, ...] = ()


@dataclass(frozen=True)
class EffectiveStepConfig:
    """The config one node's :func:`~pi2py.flow.ask` actually runs under.

    Deliberately free of credentials: it names the provider, it does not
    carry one.
    """

    provider_id: str
    model: str
    thinking_level: str  # "off"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max"|"default"
    skills: list[str] = field(default_factory=list)
    mcp_servers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FlowConfig:
    """Parsed ``pi2py.toml``: flow-wide settings plus per-node overrides."""

    name: str | None = None
    max_rounds: int | None = None
    session_dir: str | None = None
    defaults: NodeConfig = field(default_factory=NodeConfig)
    nodes: dict[str, NodeConfig] = field(default_factory=dict)
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_flow_config(path: str | Path) -> FlowConfig:
    """Read a ``pi2py.toml`` into a :class:`FlowConfig`.

    Unknown keys are ignored (forward compatibility); ``[defaults]`` and
    every ``[nodes.X]`` section validate ``thinking_level`` against
    :data:`THINKING_LEVELS` and reject unknown ones with ``ValueError``.
    """
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    flow = raw.get("flow") or {}
    providers_raw = raw.get("providers") or {}
    providers = {
        str(pid): dict(entry)
        for pid, entry in providers_raw.items()
        if isinstance(entry, dict)
    }
    defaults = _node_config_from(raw.get("defaults") or {}, "[defaults]")
    nodes = {
        str(name): _node_config_from(section, f"[nodes.{name}]")
        for name, section in (raw.get("nodes") or {}).items()
        if isinstance(section, dict)
    }
    return FlowConfig(
        name=flow.get("name"),
        max_rounds=flow.get("max_rounds"),
        session_dir=flow.get("session_dir"),
        defaults=defaults,
        nodes=nodes,
        providers=providers,
    )


def _node_config_from(section: dict[str, Any], where: str) -> NodeConfig:
    provider = section.get("provider")
    model = section.get("model")
    thinking = section.get("thinking_level", section.get("thinking"))
    skills = tuple(str(s) for s in section.get("skills") or ())
    mcp = tuple(str(s) for s in section.get("mcp_servers") or ())
    if thinking is not None:
        thinking = _check_thinking(thinking, where)
    return NodeConfig(
        provider=None if provider is None else str(provider),
        model=None if model is None else str(model),
        thinking_level=thinking,
        skills=skills,
        mcp_servers=mcp,
    )


def _check_thinking(value: object, where: str) -> str:
    value = str(value)
    if value not in THINKING_LEVELS:
        raise ValueError(
            f"{where}: invalid thinking_level {value!r}; "
            f"expected one of {sorted(THINKING_LEVELS)}"
        )
    return value


def parse_runtime_overrides(
    overrides: Sequence[str],
) -> dict[str, dict[str, str]]:
    """Parse ``--set`` strings into ``{NodeOrDefaults: {field: value}}``.

    Accepted shapes: ``Name.field=value`` (``field`` is ``thinking`` or
    ``thinking_level`` shorthand, ``model``, ``provider``, ``skills`` or
    ``mcp_servers``) and ``defaults.field=value``. Repeated ``--set`` for
    the same target merge; the last value wins.
    """
    parsed: dict[str, dict[str, str]] = {}
    for item in overrides:
        target, sep, value = item.partition("=")
        if not sep:
            raise ValueError(
                f"invalid --set {item!r}: expected Node.field=value"
            )
        target = target.strip()
        node_name, _, field_part = target.partition(".")
        if not field_part:
            raise ValueError(
                f"invalid --set {item!r}: expected Node.field=value"
            )
        if field_part == "thinking":
            field_part = "thinking_level"
        if field_part not in {
            "provider",
            "model",
            "thinking_level",
            "skills",
            "mcp_servers",
        }:
            raise ValueError(
                f"invalid --set {item!r}: unknown field {field_part!r}"
            )
        parsed.setdefault(node_name, {})[field_part] = value.strip()
    return parsed


def resolve_node_config(
    node_name: str,
    *,
    defaults: NodeConfig | None = None,
    node_configs: dict[str, NodeConfig] | None = None,
    runtime_overrides: dict[str, dict[str, str]] | None = None,
    fallback_provider_id: str = "default",
    fallback_model: str = "",
    fallback_thinking_level: str = "default",
    fallback_skills: list[str] | tuple[str, ...] | None = None,
    fallback_mcp_servers: list[str] | tuple[str, ...] | None = None,
) -> EffectiveStepConfig:
    """Merge the three config layers for one node (low -> high priority).

    Layer 1 is ``defaults`` (or the ``PiDeps`` fallback values), layer 2 is
    ``node_configs[node_name]``, layer 3 is the parsed ``--set`` overrides —
    both ``Node.field`` and ``defaults.field`` targets apply here.

    ``model`` may carry a ``provider_id/model_id`` shorthand; when it does,
    the provider prefix wins over any explicitly named provider unless the
    explicit one was set on a *higher* layer.
    """
    defaults = defaults or NodeConfig()
    node_configs = dict(node_configs or {})
    runtime_overrides = runtime_overrides or {}

    layer1 = defaults
    layer2 = node_configs.get(node_name, NodeConfig())
    def _layer(raw: dict[str, str]) -> NodeConfig:
        return NodeConfig(
            provider=raw.get("provider"),
            model=raw.get("model"),
            thinking_level=raw.get("thinking_level"),
        )

    layer1 = defaults
    layer2 = node_configs.get(node_name, NodeConfig())
    layer3 = _layer(runtime_overrides.get(node_name, {}))
    layer3_defaults = _layer(runtime_overrides.get("defaults", {}))

    merged = _merge_layers(
        layer1, layer3_defaults, layer2, layer3
    )

    provider_id, model = _split_model_ref(merged.model)
    if provider_id is None:
        provider_id = merged.provider or fallback_provider_id
    thinking = merged.thinking_level
    if thinking is None:
        thinking = fallback_thinking_level
    else:
        thinking = _check_thinking(thinking, f"--set {node_name}.thinking")
    return EffectiveStepConfig(
        provider_id=provider_id,
        model=model if model is not None else fallback_model,
        thinking_level=thinking,
        skills=[*merged.skills, *(fallback_skills or ())],
        mcp_servers=[*merged.mcp_servers, *(fallback_mcp_servers or ())],
    )


@dataclass(frozen=True)
class _Layer:
    """Internal merge view of one config layer."""

    provider: str | None
    model: str | None
    thinking_level: str | None
    skills: tuple[str, ...]
    mcp_servers: tuple[str, ...]


def _merge_layers(*layers: NodeConfig) -> _Layer:
    provider = model = thinking = None
    skills: tuple[str, ...] = ()
    mcp: tuple[str, ...] = ()
    for layer in layers:
        provider = layer.provider if layer.provider is not None else provider
        model = layer.model if layer.model is not None else model
        thinking = (
            layer.thinking_level
            if layer.thinking_level is not None
            else thinking
        )
        skills = layer.skills or skills
        mcp = layer.mcp_servers or mcp
    return _Layer(provider, model, thinking, skills, mcp)


def _split_model_ref(model: str | None) -> tuple[str | None, str | None]:
    """Split ``provider/model`` into its parts; bare ids stay ``None``-prefixed.

    A single ``/`` splits; more than one is left alone (model ids may
    contain slashes in some registries — only the unambiguous shorthand is
    honored).
    """
    if model is None or model.count("/") != 1:
        return None, model
    provider_id, _, model_id = model.partition("/")
    return (provider_id or None), (model_id or None)
