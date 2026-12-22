"""Model layer: typed provider configuration and model-id resolution.

A :class:`Provider` has the same shape as a ``models.json`` custom-provider
entry (camelCase keys accepted), validates at construction and expands
``${VAR}`` references against the environment right away. A
:class:`ModelRegistry` maps a model spec — ``"provider/model"`` or a bare
``"model"`` that is unique across providers — to a
:class:`ResolvedModel`; :meth:`ModelRegistry.from_pi_config` loads pi's own
``~/.pi/agent/models.json``.
"""

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from pi2py.errors import Pi2pyError

__all__ = (
    "ModelInfo",
    "ModelRef",
    "ModelRegistry",
    "ModelResolutionError",
    "Provider",
    "ResolvedModel",
    "expand_env",
    "pi_models_path",
)

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

PI_MODELS_FILE = Path(".pi/agent/models.json")
"""Location of pi's model catalog, relative to the home directory."""


def pi_models_path() -> Path:
    return Path.home() / PI_MODELS_FILE


def expand_env(value: Any) -> Any:
    """Replace ``${VAR}`` in every string inside ``value``.

    Containers are walked recursively; a referenced variable that is not set
    raises ``ValueError`` so a misconfigured provider fails at construction
    rather than at the first model call.
    """
    match: list[str] = []

    def sub(text: str) -> str:
        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in os.environ:
                match.append(name)
                return m.group(0)
            return os.environ[name]

        return _ENV_RE.sub(repl, text)

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return sub(node)
        if isinstance(node, Mapping):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    expanded = walk(value)
    if match:
        missing = ", ".join(dict.fromkeys(match))
        raise ValueError(f"environment variable(s) not set: {missing}")
    return expanded


class ModelCost(BaseModel):
    """Per-million-token rates, matching pi-ai's ``ModelCost``; unknown pricing is free."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    input: float = 0.0
    output: float = 0.0
    cache_read: float = Field(default=0.0, alias="cacheRead")
    cache_write: float = Field(default=0.0, alias="cacheWrite")

    def payload(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True)


class ModelInfo(BaseModel):
    """One model entry; pi's catalog fields beyond ``id`` pass through."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str
    reasoning: bool = False
    cost: ModelCost = Field(default_factory=ModelCost)
    """pi-ai crashes without it when computing usage; an entry without pricing costs nothing."""

    def payload(self) -> dict[str, Any]:
        """What was declared plus the guaranteed ``cost``; extras pass through untouched."""
        data = self.model_dump(exclude_unset=True)
        data["cost"] = self.cost.payload()
        return data


class Provider(BaseModel):
    """A models.json custom-provider entry, validated and env-expanded."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | None = None
    """Provider id; pi's ``models.json`` omits it — it defaults to the registry key."""
    name: str | None = None
    base_url: str = Field(alias="baseUrl")
    """Endpoint the sidecar sends every model request to; required."""
    api: str = "openai-completions"
    """Stream implementation: ``openai-completions``, ``anthropic-messages`` ..."""
    api_key: str | None = Field(default=None, alias="apiKey")
    headers: dict[str, str] = Field(default_factory=dict)
    session_header: str | None = Field(default=None, alias="sessionHeader")
    """Header that must carry the session id (opencode-go needs ``x-opencode-session``)."""
    compat: dict[str, Any] = Field(default_factory=dict)
    models: list[ModelInfo] = Field(default_factory=list)

    @field_validator("api")
    @classmethod
    def _api_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("api must be a stream implementation name")
        return value

    @field_validator("base_url")
    @classmethod
    def _base_url_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("baseUrl must be the provider's HTTP endpoint")
        return value

    @model_validator(mode="after")
    def _expand(self) -> Self:
        for name in ("base_url", "api_key", "headers"):
            try:
                setattr(self, name, expand_env(getattr(self, name)))
            except ValueError as exc:
                raise ModelResolutionError(f"{self.id}: {exc}") from exc
        return self

    def payload(self, model_id: str | None = None) -> dict[str, Any]:
        """The dict the sidecar expects: camelCase keys, empty fields dropped.

        ``model_id`` (the model this payload is being built for) makes the
        ``models`` array contain that id: a provider declaring no models gets
        a synthesized ``{"id": model_id}`` entry, as the sidecar requires.
        """
        data = self.model_dump(by_alias=True, exclude_none=True)
        models = [m.payload() for m in self.models]
        if not models and model_id is not None:
            models = [{"id": model_id}]
        data["models"] = models
        return {k: v for k, v in data.items() if v not in ({}, [])}

    def model(self, model_id: str) -> ModelInfo:
        """The declared model with this id.

        With no models declared the sidecar is the judge and any id is accepted.
        """
        if not self.models:
            return ModelInfo(id=model_id)
        for m in self.models:
            if m.id == model_id:
                return m
        known = ", ".join(m.id for m in self.models)
        raise ModelResolutionError(
            f"model {model_id!r} not in provider {self.id!r}; available: {known}"
        )


class ModelRef(BaseModel):
    """``provider/model`` — or a bare ``model`` when unambiguous."""

    provider: str | None = None
    id: str

    @classmethod
    def parse(cls, spec: str) -> Self:
        provider, _, model = spec.partition("/")
        if not model:
            return cls(provider=None, id=provider.strip())
        return cls(provider=provider.strip(), id=model.strip())

    def __str__(self) -> str:
        return f"{self.provider}/{self.id}" if self.provider else self.id


@dataclass(frozen=True)
class ResolvedModel:
    provider: Provider
    model: ModelInfo

    def payload(self) -> dict[str, Any]:
        return {"model": self.model.id, "provider": self.provider.payload(self.model.id)}


class ModelResolutionError(Pi2pyError, ValueError):
    """No provider offers the model, or several do and the spec is bare."""


def _validate_provider(value: Mapping[str, Any]) -> Provider:
    try:
        return Provider.model_validate(value)
    except ValidationError as exc:
        raise ModelResolutionError(str(exc)) from exc


class ModelRegistry:
    """Providers by id, with model-spec resolution."""

    def __init__(self, providers: Mapping[str, Provider | Mapping[str, Any]]) -> None:
        self.providers: dict[str, Provider] = {}
        for key, value in providers.items():
            provider = value if isinstance(value, Provider) else _validate_provider(value)
            if provider.id is None:
                provider = provider.model_copy(update={"id": key})
            if provider.id != key:
                raise ModelResolutionError(f"provider keyed {key!r} has id {provider.id!r}")
            self.providers[provider.id] = provider

    @classmethod
    def from_pi_config(cls, path: Path | str | None = None) -> Self:
        """Load ``{"providers": {...}}`` from pi's ``models.json``."""
        file = Path(path) if path is not None else pi_models_path()
        if not file.is_file():
            return cls({})
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"{file}: models.json root must be a JSON object")
        providers = data.get("providers") or {}
        if not isinstance(providers, Mapping):
            raise TypeError(f"{file}: 'providers' must be an object mapping ids to entries")
        return cls(providers)

    @classmethod
    def default(cls) -> Self:
        """The registry an :class:`pi2py.Agent` uses when none is given."""
        return cls.from_pi_config()

    def register(self, provider: Provider | Mapping[str, Any]) -> None:
        """Add (or replace) one provider."""
        validated = provider if isinstance(provider, Provider) else _validate_provider(provider)
        if validated.id is None:
            raise ModelResolutionError("a registered provider must declare its id")
        self.providers[validated.id] = validated

    def resolve(self, spec: str | ModelRef) -> ResolvedModel:
        ref = ModelRef.parse(spec) if isinstance(spec, str) else spec
        if ref.provider is not None:
            provider = self.providers.get(ref.provider)
            if provider is None:
                raise ModelResolutionError(
                    f"unknown provider {ref.provider!r}; known: {sorted(self.providers) or 'none'}"
                )
            return ResolvedModel(provider, provider.model(ref.id))
        hits = [
            ResolvedModel(p, m) for p in self.providers.values() for m in p.models if m.id == ref.id
        ]
        if not hits:
            raise ModelResolutionError(
                f"no provider offers model {ref.id!r}; known: {self._catalog() or 'none'}"
            )
        if len(hits) > 1:
            candidates = ", ".join(f"{h.provider.id}/{h.model.id}" for h in hits)
            raise ModelResolutionError(
                f"model {ref.id!r} is ambiguous; qualify it as provider/model: {candidates}"
            )
        return hits[0]

    def _catalog(self) -> str:
        return ", ".join(f"{p.id}/{m.id}" for p in self.providers.values() for m in p.models)
