"""Model layer: typed Provider, ModelRef parsing, and registry resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pi2py.model import ModelRef, ModelRegistry, ModelResolutionError, Provider, expand_env


@pytest.fixture(autouse=True)
def _acme_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACME_KEY", "k")


PROVIDER = {
    "id": "acme",
    "baseUrl": "https://acme.test/v1",
    "api": "openai-completions",
    "apiKey": "${ACME_KEY}",
    "models": [{"id": "m-small"}, {"id": "m-big", "reasoning": True}],
}


def test_expand_env_walks_containers_and_rejects_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K1", "v1")
    assert expand_env({"a": "${K1}", "b": ["${K1}", 2], "c": "$K1"}) == {
        "a": "v1",
        "b": ["v1", 2],
        "c": "$K1",
    }
    with pytest.raises(ValueError, match="NOPE"):
        expand_env("${NOPE}")


def test_provider_accepts_models_json_shape_and_emits_sidecar_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ACME_KEY", "sk-1")
    p = Provider.model_validate(PROVIDER)
    assert p.api_key == "sk-1"
    assert p.models[1].reasoning is True
    payload = p.payload()
    assert payload["id"] == "acme"
    assert payload["baseUrl"] == "https://acme.test/v1"
    assert payload["apiKey"] == "sk-1"
    assert payload["models"][0] == {"id": "m-small"}
    assert "sessionHeader" not in payload


def test_provider_missing_env_var_fails_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACME_KEY", raising=False)
    with pytest.raises(ValidationError, match="ACME_KEY"):
        Provider.model_validate(PROVIDER)


def test_model_ref_parses_provider_and_bare_id() -> None:
    assert ModelRef.parse("acme/m-big") == ModelRef(provider="acme", id="m-big")
    assert ModelRef.parse("m-big") == ModelRef(provider=None, id="m-big")
    assert str(ModelRef(provider="acme", id="m-big")) == "acme/m-big"


def test_registry_resolves_qualified_and_unique_bare_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACME_KEY", "k")
    reg = ModelRegistry(
        {"acme": PROVIDER, "other": {**PROVIDER, "id": "other", "models": [{"id": "x"}]}}
    )
    resolved = reg.resolve("acme/m-small")
    assert resolved.provider.id == "acme"
    assert resolved.model.id == "m-small"
    assert reg.resolve("x").provider.id == "other"


def test_registry_rejects_unknown_and_ambiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACME_KEY", "k")
    reg = ModelRegistry(
        {"acme": PROVIDER, "b": {**PROVIDER, "id": "b"}, "c": {**PROVIDER, "id": "c"}}
    )
    with pytest.raises(ModelResolutionError, match="nope"):
        reg.resolve("nope")
    with pytest.raises(ModelResolutionError, match="acme/m-small"):
        reg.resolve("m-small")  # in all three providers
    with pytest.raises(ModelResolutionError, match="unknown provider"):
        reg.resolve("nope/m-small")


def test_registry_from_pi_config(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"$schema": "...", "providers": {"acme": PROVIDER}}), "utf-8")
    reg = ModelRegistry.from_pi_config(path)
    assert set(reg.providers) == {"acme"}


def test_registry_default_reads_pi_models_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACME_KEY", "k")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".pi/agent").mkdir(parents=True)
    (tmp_path / ".pi/agent/models.json").write_text(json.dumps({"providers": {"acme": PROVIDER}}))
    assert "acme" in ModelRegistry.default().providers


def test_minimal_inline_provider_needs_only_id() -> None:
    """A hand-written provider dict gets pi's defaults; the sidecar is the final judge."""
    provider = Provider.model_validate({"id": "p", "apiKey": "k"})
    assert provider.api == "openai-completions"
    assert provider.payload() == {"id": "p", "apiKey": "k", "api": "openai-completions"}
