r"""pi2py — call pi's agent runtime (@earendil-works/pi-agent-core) from Python.

The transport layer handles node discovery, first-run sidecar install, and
JSONL protocol clients — :class:`PiProcess` (threads) and
:class:`AsyncPiProcess` (asyncio). On top of it, :class:`Agent` /
:class:`AsyncAgent` hold a conversation with a pi agent over any
models.json provider — :meth:`Agent.prompt` returns a :class:`Reply`,
:meth:`Agent.stream` yields :class:`AgentEvent`\ s live.
"""

from pi2py._install import SidecarInstallError, ensure_sidecar, sidecar_cache_dir
from pi2py._node import MIN_NODE, NodeNotFoundError, find_node
from pi2py.agent import (
    Agent,
    AgentError,
    AgentEvent,
    EventStream,
    McpServer,
    Reply,
    ThinkingLevel,
    Usage,
)
from pi2py.async_agent import AsyncAgent, AsyncEventStream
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
    "AgentError",
    "AgentEvent",
    "AsyncAgent",
    "AsyncEventStream",
    "AsyncPiProcess",
    "EventStream",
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
    "Reply",
    "ResolvedModel",
    "RunPrinter",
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
