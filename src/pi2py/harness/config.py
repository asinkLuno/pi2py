"""Harness configuration: a pure Pydantic model for global defaults + per-node overrides.

:class:`HarnessSettings` reads nothing on its own — downstream applications
own configuration loading and hand the values over, e.g. by nesting the
model inside their own settings class::

    class AppConfig(BaseModel):
        agent: HarnessSettings = Field(default_factory=HarnessSettings)
"""

from pathlib import Path  # noqa: TC003 — pydantic resolves it at runtime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pi2py.agent import Agent, McpServer, ThinkingLevel
from pi2py.model import ModelRegistry, Provider
from pi2py.tools import Tool  # noqa: TC001 — pydantic resolves it at runtime

if TYPE_CHECKING:
    from pi2py.transport import ProcessHandle

__all__ = ("HarnessSettings", "NodeSettings")


class NodeSettings(BaseModel):
    """Overrides for one node; every field falls back to the harness default."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str | None = None
    provider: Provider | None = None
    instructions: str | list[str] | None = None
    skills: list[Path] | None = None
    """Unset (``None``) falls back to the harness-level skills; ``[]`` disables them."""
    include_default_skills: bool | None = None
    thinking_level: ThinkingLevel | None = None
    run_timeout: float | None = Field(default=None, gt=0)
    session: bool = False
    mcp_servers: list[McpServer] | None = None
    tools: list[Tool] | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    audit_dir: Path | None = None
    extensions: list[str | Path] | None = None
    cwd: str | Path | None = None
    structured_retries: int | None = Field(default=None, ge=0)

    def with_overrides(self, **overrides: Any) -> NodeSettings:
        """A copy where each given, non-``None`` override replaces the field."""
        return self.model_copy(update={k: v for k, v in overrides.items() if v is not None})

    def filled_from(self, defaults: NodeSettings) -> NodeSettings:
        """These settings with every field they leave unset taken from ``defaults``."""
        return defaults.with_overrides(**vars(self))


class HarnessSettings(BaseModel):
    """Global defaults plus per-node overrides, plus where the Node sidecar comes from."""

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    model: str | None = None
    provider: Provider | None = None
    providers: dict[str, Provider] = Field(default_factory=dict)
    thinking_level: ThinkingLevel | None = None
    run_timeout: float | None = Field(default=None, gt=0)
    skills: list[Path] = Field(default_factory=list)
    include_default_skills: bool = False
    nodes: dict[str, NodeSettings] = Field(default_factory=dict)
    mcp_servers: list[McpServer] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    max_tokens: int | None = Field(default=None, gt=0)
    audit_dir: Path | None = None
    extensions: list[str | Path] = Field(default_factory=list)
    cwd: str | Path | None = None
    structured_retries: int | None = Field(default=None, ge=0)
    node_path: str | None = None
    """Node.js binary for the sidecar; ``None`` searches PATH and the usual install locations."""
    sidecar_dir: Path | None = None
    """Where the sidecar is installed; ``None`` uses the platform user cache directory."""

    @field_validator("providers", mode="before")
    @classmethod
    def _provider_id_from_key(cls, providers: Any) -> Any:
        """``{"acme": {...}}`` names the provider ``acme`` unless the entry says otherwise."""
        if isinstance(providers, dict):
            return {
                key: {**value, "id": value.get("id", key)} if isinstance(value, dict) else value
                for key, value in providers.items()
            }
        return providers

    def node(self, node_id: str) -> NodeSettings:
        """The node's settings with every field it leaves unset filled from the harness defaults."""
        defaults = NodeSettings(
            model=self.model,
            provider=self.provider,
            thinking_level=self.thinking_level,
            run_timeout=self.run_timeout,
            skills=self.skills,
            include_default_skills=self.include_default_skills,
            mcp_servers=self.mcp_servers,
            tools=self.tools,
            max_tokens=self.max_tokens,
            audit_dir=self.audit_dir,
            extensions=self.extensions,
            cwd=self.cwd,
            structured_retries=self.structured_retries,
        )
        return self.nodes.get(node_id, NodeSettings()).filled_from(defaults)

    def registry(self) -> ModelRegistry | None:
        return ModelRegistry(self.providers) if self.providers else None

    def agent(
        self,
        node_id: str | None = None,
        *,
        process: ProcessHandle | None = None,
        registry: ModelRegistry | None = None,
        name: str | None = None,
        **overrides: Any,
    ) -> Agent:
        """Build an :class:`~pi2py.Agent` from global defaults + optional ``node_id`` overrides.

        Lets callers that drive :class:`Agent` directly (without :class:`Harness`)
        share the exact same global-default + per-node override config model.
        """
        base = self.node(node_id) if node_id is not None else self.node("")
        cfg = base.with_overrides(**overrides)
        if cfg.model is None:
            target = f"node {node_id!r}" if node_id else "agent"
            raise ValueError(
                f"{target} needs a model: set model globally or on nodes.{node_id or '<name>'}"
            )
        extra: dict[str, Any] = {}
        if cfg.structured_retries is not None:
            extra["structured_retries"] = cfg.structured_retries
        return Agent(
            model=cfg.model,
            provider=cfg.provider,
            registry=registry if registry is not None else self.registry(),
            instructions=cfg.instructions,
            skills=cfg.skills or None,
            include_default_skills=bool(cfg.include_default_skills),
            thinking_level=cfg.thinking_level,
            run_timeout=cfg.run_timeout,
            process=process,
            mcp_servers=cfg.mcp_servers or [],
            tools=cfg.tools or (),
            max_tokens=cfg.max_tokens,
            audit_dir=cfg.audit_dir,
            extensions=cfg.extensions or None,
            cwd=cfg.cwd,
            name=name or node_id,
            node_path=self.node_path,
            sidecar_dir=self.sidecar_dir,
            **extra,
        )
