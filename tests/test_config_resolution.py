"""Config: two-layer priority (flow defaults < node config), TOML provider resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pi2py.config import FlowConfig, NodeConfig, load_flow_config

if TYPE_CHECKING:
    from pathlib import Path

TOML = """
[flow]
name = "plan-code-review"
max_rounds = 2
session_dir = "logs/sessions"

[providers.fast]
baseUrl = "https://fast.example/api"
api = "openai-completions"
apiKey = "k"

[nodes.Plan]
model = "dots3-note-prev"
thinking_level = "high"

[nodes.Review]
provider = "fast"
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
    assert config.nodes["Plan"].model == "dots3-note-prev"
    assert config.nodes["Plan"].thinking_level == "high"
    assert config.nodes["Plan"].provider is None


def test_toml_provider_reference_resolves_to_the_full_dict(config: FlowConfig) -> None:
    provider = config.nodes["Review"].provider
    assert provider is not None
    assert provider["id"] == "fast"  # injected from the section name
    assert provider["baseUrl"] == "https://fast.example/api"
    assert provider["apiKey"] == "k"


def test_unknown_provider_reference_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pi2py.toml"
    path.write_text('[nodes.Plan]\nprovider = "nope"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="nope"):
        load_flow_config(path)


@pytest.mark.parametrize("level", ["ultra", "default"])
def test_invalid_thinking_level_is_rejected_in_toml(tmp_path: Path, level: str) -> None:
    path = tmp_path / "pi2py.toml"
    path.write_text(f'[nodes.Plan]\nthinking_level = "{level}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="thinking_level"):
        load_flow_config(path)


def test_node_config_defaults_mean_fall_through() -> None:
    cfg = NodeConfig()
    assert cfg.provider is None
    assert cfg.model is None
    assert cfg.thinking_level is None
