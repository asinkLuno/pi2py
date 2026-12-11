"""Config resolution: 3-layer priority, provider/model shorthand, validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pi2py.config import (
    EffectiveStepConfig,
    FlowConfig,
    NodeConfig,
    load_flow_config,
    parse_runtime_overrides,
    resolve_node_config,
)

if TYPE_CHECKING:
    from pathlib import Path

TOML = """
[flow]
name = "plan-code-review"
max_rounds = 2
session_dir = "logs/sessions"

[defaults]
provider = "dianxian-note"
model = "dots3-note-prev"
thinking_level = "medium"

[nodes.Plan]
model = "dots3-note-prev"
thinking_level = "high"

[nodes.Review]
model = "dots3-note-fast"
thinking_level = "low"
"""


@pytest.fixture
def config(tmp_path: Path) -> FlowConfig:
    path = tmp_path / "pi2py.toml"
    path.write_text(TOML, encoding="utf-8")
    return load_flow_config(path)


def test_load_flow_config_parses_all_sections(config: FlowConfig) -> None:
    assert config.name == "plan-code-review"
    assert config.max_rounds == 2
    assert config.session_dir == "logs/sessions"
    assert config.defaults.model == "dots3-note-prev"
    assert config.nodes["Plan"].thinking_level == "high"


def test_node_layer_beats_defaults(config: FlowConfig) -> None:
    resolved = resolve_node_config(
        "Plan",
        defaults=config.defaults,
        node_configs=config.nodes,
    )
    assert resolved == EffectiveStepConfig(
        provider_id="dianxian-note",
        model="dots3-note-prev",
        thinking_level="high",
    )


def test_fallback_values_fill_every_gap(config: FlowConfig) -> None:
    resolved = resolve_node_config(
        "Unknown",
        defaults=config.defaults,
        node_configs=config.nodes,
        fallback_thinking_level="low",
    )
    assert resolved.thinking_level == "medium"  # defaults, not fallback
    resolved = resolve_node_config("Unknown", fallback_provider_id="p1")
    assert resolved.provider_id == "p1"


def test_runtime_override_beats_everything() -> None:
    resolved = resolve_node_config(
        "Plan",
        defaults=NodeConfig(model="m-default", thinking_level="low"),
        node_configs={"Plan": NodeConfig(thinking_level="high")},
        runtime_overrides=parse_runtime_overrides(["Plan.thinking=max"]),
    )
    assert resolved.thinking_level == "max"


def test_defaults_override_applies_to_every_node() -> None:
    resolved = resolve_node_config(
        "Code",
        defaults=NodeConfig(model="m-default", thinking_level="low"),
        runtime_overrides=parse_runtime_overrides(["defaults.thinking=high"]),
    )
    assert resolved.thinking_level == "high"


def test_provider_model_shorthand_splits_and_wins() -> None:
    resolved = resolve_node_config(
        "Review",
        defaults=NodeConfig(provider="p-default", model="m-default"),
        runtime_overrides=parse_runtime_overrides(["Review.model=openai/gpt-5-mini"]),
    )
    assert resolved.provider_id == "openai"
    assert resolved.model == "gpt-5-mini"


def test_explicit_provider_beats_nothing_but_survives_shorthand() -> None:
    """Bare model ids keep the explicitly named provider."""
    resolved = resolve_node_config(
        "Review",
        defaults=NodeConfig(provider="p-a", model="p-b/m1"),
    )
    assert resolved.provider_id == "p-b"
    assert resolved.model == "m1"

    resolved = resolve_node_config(
        "Review",
        defaults=NodeConfig(provider="p-a", model="m1"),
    )
    assert resolved.provider_id == "p-a"


def test_thinking_shorthand_and_repeated_sets_merge() -> None:
    overrides = parse_runtime_overrides(["Plan.thinking=max", "Plan.thinking_level=high"])
    assert overrides["Plan"]["thinking_level"] == "high"  # last wins


@pytest.mark.parametrize(
    "bad",
    ["Plan", "Plan.unknown=x", "=x"],
)
def test_malformed_set_strings_are_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match=r"--set|invalid"):
        parse_runtime_overrides([bad])


def test_invalid_thinking_level_is_rejected_in_toml(tmp_path: Path) -> None:
    path = tmp_path / "pi2py.toml"
    path.write_text('[nodes.Plan]\nthinking_level = "ultra"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="thinking_level"):
        load_flow_config(path)


def test_invalid_thinking_level_is_rejected_in_overrides() -> None:
    with pytest.raises(ValueError, match="thinking"):
        resolve_node_config(
            "Plan",
            runtime_overrides=parse_runtime_overrides(["Plan.thinking=ultra"]),
        )


def test_effective_step_config_never_carries_secrets() -> None:
    fields = set(EffectiveStepConfig.__dataclass_fields__)
    assert not any("key" in f or "secret" in f or "token" in f for f in fields)
