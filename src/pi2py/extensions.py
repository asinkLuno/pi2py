"""Default pi extension packages loaded for every :class:`pi2py.Agent`.

pi installs npm extensions under ``~/.pi/agent/npm/node_modules``. pi2py
loads the editing/context packages by default; a package that is not
installed is skipped (explicit ``extensions`` paths still fail fast).
"""

from pathlib import Path

__all__ = ("DEFAULT_EXTENSION_PACKAGES", "default_extension_paths")

DEFAULT_EXTENSION_PACKAGES = ("billion-context", "pi-hashline-edit-pro")


def default_extension_paths() -> list[Path]:
    """Installed default extension package directories, in load order."""
    root = Path.home() / ".pi" / "agent" / "npm" / "node_modules"
    return [root / name for name in DEFAULT_EXTENSION_PACKAGES if (root / name).is_dir()]
