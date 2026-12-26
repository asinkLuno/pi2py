"""Harness configuration: pure Pydantic models for global defaults + per-node overrides.

:class:`HarnessSettings` is a plain :class:`pydantic.BaseModel` so downstream
applications can embed it directly inside their own configuration schema
(TOML, ``.env``, CLI flags, etc.) without fighting a second config loader::

    class AppSettings(BaseSettings):
        agent: HarnessSettings = Field(default_factory=HarnessSettings)

For standalone scripts that want ``PI2PY_*`` env vars / ``.env`` /
``pi2py.toml`` loading, call :meth:`HarnessSettings.from_env` explicitly.
"""

from pathlib import Path  # noqa: TC003 — pydantic resolves it at runtime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pydantic_settings.sources import TomlConfigSettingsSource

from pi2py.agent import Agent, McpServer
from pi2py.config import ThinkingLevel  # noqa: TC001 — pydantic resolves it at runtime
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


class _HarnessFields(BaseModel):
    """Shared fields for :class:`HarnessSettings` and :class:`_EnvHarnessSettings`."""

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

    @field_validator("providers", mode="before")
    @classmethod
    def _provider_id_from_key(cls, providers: Any) -> Any:
        """``[providers.acme]`` is the provider's id unless the table says otherwise."""
        if isinstance(providers, dict):
            return {
                key: {**value, "id": value.get("id", key)} if isinstance(value, dict) else value
                for key, value in providers.items()
            }
        return providers


class HarnessSettings(_HarnessFields):
    """Global defaults plus per-node overrides; embeddable in downstream configs."""

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    @classmethod
    def from_env(cls, **overrides: Any) -> HarnessSettings:
        """Load from (highest first) ``overrides``, ``PI2PY_*`` env vars, ``.env`` and ``pi2py.toml``."""
        loaded = _EnvHarnessSettings(**overrides)
        return cls.model_validate(vars(loaded))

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
            **extra,
        )


class _EnvHarnessSettings(BaseSettings, _HarnessFields):
    """Standalone env/dotenv/toml loader backing :meth:`HarnessSettings.from_env`."""

    model_config = SettingsConfigDict(
        env_prefix="PI2PY_",
        env_file=".env",
        toml_file="pi2py.toml",
        extra="ignore",
        nested_model_default_partial_update=True,
        arbitrary_types_allowed=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )
