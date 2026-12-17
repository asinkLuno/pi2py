"""Native pi-style skills: metadata in the prompt, bodies loaded on demand.

Mirrors pi's harness-level skill mechanism (pi-coding-agent
``core/skills.js``): a skill is a markdown file with YAML frontmatter
(``name``, ``description``, ``disable-model-invocation``). Instead of
force-injecting every body into the system prompt, the agent lists each
skill's name/description/location in an ``<available_skills>`` block and
the model loads a matching skill's file through the sidecar's
``read_skill`` tool only when the task calls for it.

Frontmatter parsing covers the flat ``key: value`` subset the skill spec
needs; quoted values are unquoted and ``#`` comment lines are ignored.
Multi-line or nested YAML is out of scope — name/description are
single-line scalars in practice.

Discovery rules (per pi):

- a directory containing ``SKILL.md`` is a skill root — no recursion into it;
- otherwise, direct ``.md`` children of the scanned root are skills, and
  subdirectories are searched (recursively) for further ``SKILL.md`` roots;
- a skill without a ``description`` is skipped; the ``name`` falls back to
  the parent directory name; name collisions keep the first skill and warn.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z0-9-]+$")
_OPENING_RE = re.compile(r"^---\r?\n")
_CLOSING_RE = re.compile(r"\r?\n---")
_MAX_NAME_LENGTH = 64
_MAX_DESCRIPTION_LENGTH = 1024

__all__ = ["Skill", "default_skill_dirs", "load_skill", "load_skills"]


def _split_frontmatter(text: str) -> tuple[str, str]:
    """Split leading YAML frontmatter into ``(block, body)``.

    First closing fence only: ``---`` rules in the body come after it and
    stay in the body.
    """
    opening = _OPENING_RE.match(text)
    if opening is None:
        return "", text
    closing = _CLOSING_RE.search(text, opening.end())
    if closing is None:
        return "", text
    return text[opening.end() : closing.start()], text[closing.end() :].lstrip("\r\n")


def _parse_frontmatter(block: str) -> dict[str, str]:
    """Parse the flat ``key: value`` subset of YAML the skill spec needs."""
    out: dict[str, str] = {}
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if m is None:
            continue
        key, value = m.group(1), m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


@dataclass(frozen=True)
class Skill:
    """One discovered skill: routing metadata plus where its file lives."""

    name: str
    description: str
    file_path: Path
    """Absolute path of the skill's markdown file (the ``<location>``)."""
    base_dir: Path
    """Skill directory (parent of the file) — ``read_skill``'s read scope."""
    disable_model_invocation: bool = False
    """Excluded from the prompt block; only ``prompt(skill=...)`` reaches it."""

    def payload(self) -> dict[str, object]:
        """Sidecar wire shape for the ``agent.run`` ``skills`` field."""
        return {
            "name": self.name,
            "description": self.description,
            "filePath": str(self.file_path),
            "baseDir": str(self.base_dir),
            **({"disableModelInvocation": True} if self.disable_model_invocation else {}),
        }


def load_skill(path: str | Path) -> str:
    """Read a skill's body — for explicit forced injection (``prompt(skill=...)``).

    ``path`` is a SKILL.md file, a directory containing one, or any markdown
    file. YAML frontmatter is stripped — it carries routing metadata
    (name/description), not instructions.
    """
    file = Path(path)
    if file.is_dir():
        file = file / "SKILL.md"
    _, body = _split_frontmatter(file.read_text(encoding="utf-8"))
    return body


def _skill_from_file(path: Path) -> Skill | None:
    """Build one :class:`Skill` from a markdown file, or ``None`` to skip it.

    Follows pi: no ``description`` means the skill is not loaded; a bad
    ``name`` or an oversized field only warns — the skill stays.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        log.warning("cannot read skill file %s: %r", path, exc)
        return None
    block, _ = _split_frontmatter(text)
    fm = _parse_frontmatter(block)
    description = fm.get("description", "")
    if not description.strip():
        # Only a declared SKILL.md merits a warning; loose markdown without
        # a description is not a skill, same as pi.
        if path.name == "SKILL.md":
            log.warning("skill has no description, skipped: %s", path)
        return None

    name = fm.get("name") or path.parent.name
    if len(name) > _MAX_NAME_LENGTH:
        log.warning("skill name exceeds %d characters: %s (%s)", _MAX_NAME_LENGTH, name, path)
    if not _NAME_RE.match(name):
        log.warning(
            "skill name contains invalid characters (lowercase a-z, 0-9, hyphens): %s (%s)",
            name,
            path,
        )
    elif name.startswith("-") or name.endswith("-"):
        log.warning("skill name must not start or end with a hyphen: %s (%s)", name, path)
    if len(description) > _MAX_DESCRIPTION_LENGTH:
        log.warning(
            "skill description exceeds %d characters: %s (%s)", _MAX_DESCRIPTION_LENGTH, name, path
        )

    resolved = path.resolve()
    return Skill(
        name=name,
        description=description,
        file_path=resolved,
        base_dir=resolved.parent,
        disable_model_invocation=fm.get("disable-model-invocation") == "true",
    )


def _skills_from_dir(directory: Path, *, root_files: bool = True) -> list[Skill]:
    """Scan one directory level the way pi does.

    A ``SKILL.md`` here ends the scan (its directory is a skill root);
    otherwise loose ``.md`` children count only at the scan root, and
    subdirectories are searched for further ``SKILL.md`` roots.
    """
    root_skill = directory / "SKILL.md"
    if root_skill.is_file():
        skill = _skill_from_file(root_skill)
        return [skill] if skill is not None else []
    out: list[Skill] = []
    try:
        entries = sorted(directory.iterdir())
    except OSError as exc:
        log.warning("cannot read skill directory %s: %r", directory, exc)
        return out
    for entry in entries:
        if entry.name.startswith(".") or entry.name == "node_modules":
            continue
        if entry.is_dir():
            out.extend(_skills_from_dir(entry, root_files=False))
        elif root_files and entry.is_file() and entry.suffix == ".md":
            skill = _skill_from_file(entry)
            if skill is not None:
                out.append(skill)
    return out


def load_skills(paths: Sequence[str | Path]) -> list[Skill]:
    """Load skills from files or directories, pi's discovery rules.

    Each path is a ``.md`` file or a directory (scanned per the module
    docstring). Same-file duplicates (symlinks) load once; a name
    collision keeps the first skill and warns, like pi.
    """
    skills: list[Skill] = []
    by_name: dict[str, Skill] = {}
    seen_files: set[Path] = set()
    for raw in paths:
        path = Path(raw).expanduser()
        if not path.exists():
            log.warning("skill path does not exist: %s", path)
            continue
        if path.is_dir():
            found = _skills_from_dir(path)
        elif path.is_file() and path.suffix == ".md":
            skill = _skill_from_file(path)
            found = [skill] if skill is not None else []
        else:
            log.warning("skill path is not a markdown file or directory: %s", path)
            continue
        for skill in found:
            if skill.file_path in seen_files:
                continue
            seen_files.add(skill.file_path)
            existing = by_name.get(skill.name)
            if existing is not None:
                log.warning(
                    'skill name "%s" collision: keeping %s, skipping %s',
                    skill.name,
                    existing.file_path,
                    skill.file_path,
                )
                continue
            by_name[skill.name] = skill
            skills.append(skill)
    return skills


def default_skill_dirs() -> list[Path]:
    """The standard pi / Agent-Skills locations, existing directories only.

    User-level: ``~/.pi/agent/skills`` and ``~/.agents/skills``; project
    level: the cwd's ``.pi/skills`` and ``.agents/skills`` (pi walks up to
    the repository root for the latter — pi2py only checks the cwd).
    """
    home = Path.home()
    base = Path.cwd()
    candidates = [
        home / ".pi" / "agent" / "skills",
        home / ".agents" / "skills",
        base / ".pi" / "skills",
        base / ".agents" / "skills",
    ]
    return [d for d in candidates if d.is_dir()]
