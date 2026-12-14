"""pi2py — call pi's agent runtime (@earendil-works/pi-agent-core) from Python.

The transport layer handles node discovery, first-run sidecar install, and
JSONL protocol clients — :class:`PiProcess` (threads) and
:class:`AsyncPiProcess` (asyncio). On top of it, the agno-style
:class:`Agent` / :class:`AsyncAgent` facades run prompts over any
models.json provider, stream them as :class:`RunEvent`, and render them
with rich (:class:`RunPrinter` / ``print_response``).
"""

from pi2py._install import SidecarInstallError, ensure_sidecar, sidecar_cache_dir
from pi2py._node import MIN_NODE, NodeNotFoundError, find_node
from pi2py.agent import (
    Agent,
    McpServer,
    RunError,
    RunEvent,
    RunOutput,
    RunStream,
    Session,
    ThinkingLevel,
    Usage,
)
from pi2py.async_agent import AsyncAgent, AsyncRunStream, AsyncSession
from pi2py.async_transport import AsyncPiProcess
from pi2py.config import Pi2pyConfig
from pi2py.model import (
    ModelInfo,
    ModelRef,
    ModelRegistry,
    ModelResolutionError,
    Provider,
    ResolvedModel,
)
from pi2py.render import RunPrinter
from pi2py.skills import Skill, default_skill_dirs, load_skill, load_skills
from pi2py.structured import StructuredOutputError, parse_structured, schema_prompt
from pi2py.transport import (
    PiProcess,
    PiProcessError,
    SidecarCommandError,
    SidecarTimeout,
)

__version__ = "0.1.0"

__all__ = [
    "MIN_NODE",
    "Agent",
    "AsyncAgent",
    "AsyncPiProcess",
    "AsyncRunStream",
    "AsyncSession",
    "McpServer",
    "ModelInfo",
    "ModelRef",
    "ModelRegistry",
    "ModelResolutionError",
    "NodeNotFoundError",
    "Pi2pyConfig",
    "PiProcess",
    "PiProcessError",
    "Provider",
    "ResolvedModel",
    "RunError",
    "RunEvent",
    "RunOutput",
    "RunPrinter",
    "RunStream",
    "Session",
    "SidecarCommandError",
    "SidecarInstallError",
    "SidecarTimeout",
    "Skill",
    "StructuredOutputError",
    "ThinkingLevel",
    "Usage",
    "default_skill_dirs",
    "ensure_sidecar",
    "find_node",
    "load_skill",
    "load_skills",
    "parse_structured",
    "schema_prompt",
    "sidecar_cache_dir",
]
