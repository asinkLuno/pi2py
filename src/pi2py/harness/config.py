"""Harness configuration: global defaults plus per-node overrides.

Values come from (highest first) explicit arguments, ``PI2PY_*`` environment
variables, ``.env`` and ``pi2py.toml`` in the working directory::

    db_path = "runs.db"
    model = "dots3-note-prev"
    provider = "dianxian-note"          # id from providers below, or an inline table

    [nodes.score]
    model = "gpt-5"
    thinking_level = "high"
    mcp_servers = []             # 该节点不接 MCP server；不写则沿用全局列表

    [providers.dianxian-note]
    api = "openai-completions"
    base_url = "https://…"
    api_key = "${DIANXIAN_API_KEY}"
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pydantic_settings.sources import TomlConfigSettingsSource

from pi2py.agent import McpServer  # noqa: TC001 — pydantic resolves it at runtime
from pi2py.config import ThinkingLevel  # noqa: TC001 — pydantic resolves it at runtime
from pi2py.harness.db import DEFAULT_BLOB_THRESHOLD
from pi2py.model import ModelRegistry, Provider
from pi2py.skills import default_skill_dirs

__all__ = ("HarnessSettings", "NodeSettings")


class NodeSettings(BaseModel):
    """Overrides for one node; every field falls back to the harness default."""

    model: str | None = None
    provider: Provider | None = None
    instructions: str | list[str] | None = None
    skills: list[Path] = Field(default_factory=list)
    thinking_level: ThinkingLevel | None = None
    run_timeout: float | None = Field(default=None, gt=0)
    session: bool = False
    mcp_servers: list[McpServer] | None = None

    def with_overrides(self, **overrides: Any) -> NodeSettings:
        """A copy where each given, non-``None`` override replaces the field."""
        return self.model_copy(update={k: v for k, v in overrides.items() if v is not None})

    def filled_from(self, defaults: NodeSettings) -> NodeSettings:
        """These settings with every field they leave unset taken from `defaults`."""
        return defaults.with_overrides(**vars(self))


class HarnessSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PI2PY_",
        env_file=".env",
        toml_file="pi2py.toml",
        extra="ignore",
        nested_model_default_partial_update=True,
    )

    db_path: Path = Path("pi2py.db")
    blob_dir: Path | None = None
    blob_threshold: int = Field(default=DEFAULT_BLOB_THRESHOLD, ge=0)
    model: str | None = None
    provider: Provider | None = None
    providers: dict[str, Provider] = Field(default_factory=dict)
    thinking_level: ThinkingLevel | None = None
    run_timeout: float | None = Field(default=None, gt=0)
    skills: list[Path] = Field(default_factory=default_skill_dirs)
    nodes: dict[str, NodeSettings] = Field(default_factory=dict)
    mcp_servers: list[McpServer] = Field(default_factory=list)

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

    @classmethod  # pydantic-settings calls it as cls.settings_customise_sources(settings_cls, …)
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # defaults are last so an absent toml file simply changes nothing
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    def node(self, node_id: str) -> NodeSettings:
        """The node's settings with every field it leaves unset filled from the harness defaults."""
        defaults = NodeSettings(
            model=self.model,
            provider=self.provider,
            thinking_level=self.thinking_level,
            run_timeout=self.run_timeout,
            skills=self.skills,
            mcp_servers=self.mcp_servers,
        )
        return self.nodes.get(node_id, NodeSettings()).filled_from(defaults)

    def registry(self) -> ModelRegistry | None:
        return ModelRegistry(self.providers) if self.providers else None
