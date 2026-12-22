"""First-run installation of the Node sidecar into the user cache.

The wheel ships src/pi2py/node/ (sidecar.mjs + package.json +
package-lock.json). At first use we copy those into a versioned cache
directory and run `npm ci` there, so the pi dependency tree is installed
exactly as locked, once, without touching site-packages.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import uuid
from importlib.resources import files
from pathlib import Path

import platformdirs

from pi2py._node import find_node
from pi2py.config import Pi2pyConfig
from pi2py.errors import Pi2pyError

LOCK_FILES = ("package.json", "package-lock.json")
SIDECAR_FILES = ("sidecar.mjs", *LOCK_FILES)


class SidecarInstallError(Pi2pyError):
    """The Node sidecar dependency install failed."""


def _resource_bytes(name: str) -> bytes:
    return (files("pi2py") / "node" / name).read_bytes()


def _hash_files(names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(_resource_bytes(name))
    return digest.hexdigest()[:12]


def _sidecar_hash() -> str:
    """Content hash of the shipped sidecar files — any change re-installs.

    Hashing only the lockfile would run a stale sidecar.mjs from the cache
    after upgrades that don't touch dependencies.
    """
    return _hash_files(SIDECAR_FILES)


def _dir_matches_lock(directory: Path) -> bool:
    for name in LOCK_FILES:
        path = directory / name
        if not path.is_file() or path.read_bytes() != _resource_bytes(name):
            return False
    return True


def _sync_script_if_stale(directory: Path) -> None:
    script = directory / "sidecar.mjs"
    expected = _resource_bytes("sidecar.mjs")
    if not script.is_file() or script.read_bytes() != expected:
        tmp = directory / f".sidecar-{os.getpid()}-{uuid.uuid4().hex[:6]}.mjs"
        tmp.write_bytes(expected)
        tmp.replace(script)


def sidecar_cache_dir() -> Path:
    """Where the installed sidecar (with node_modules) lives.

    $PI2PY_SIDECAR_DIR overrides the default cache location (useful for
    tests and for sharing one install across projects).
    """
    if override := Pi2pyConfig().sidecar_dir:
        return override
    return platformdirs.user_cache_path("pi2py") / f"sidecar-{_sidecar_hash()}"


def _npm_path() -> str:
    # absolute: npm ci runs with cwd=directory, not the caller's cwd
    node = os.path.abspath(find_node())
    # npm ships with node; prefer the one sitting next to the binary.
    for sibling in (Path(node).with_name("npm"), Path(node).with_name("npm.cmd")):
        if sibling.is_file():
            return str(sibling)
    if found := shutil.which("npm"):
        return found
    raise SidecarInstallError(f"npm not found next to {node} or on PATH")


def _looks_like_our_sidecar(directory: Path) -> bool:
    """A directory we are willing to replace: our own recognizable layout."""
    return (directory / "sidecar.mjs").is_file() and (directory / "package.json").is_file()


def _run_npm_ci(directory: Path) -> None:
    npm = _npm_path()
    try:
        result = subprocess.run(
            [npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SidecarInstallError(f"`npm ci` failed to run in {directory}: {exc}") from exc
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-2000:]
        raise SidecarInstallError(
            f"`npm ci` failed in {directory}:\n{tail}\n"
            "This is a one-time install; simply retry. If it looks like a network issue, "
            "configure an npm registry mirror (npm_config_registry env var or ~/.npmrc)."
        )


def ensure_sidecar() -> Path:
    """Return a cache dir containing sidecar.mjs + node_modules, installing on first use."""
    target = sidecar_cache_dir()
    if (target / ".complete").is_file() and _dir_matches_lock(target):
        _sync_script_if_stale(target)
        return target

    staging = target.parent / f".staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        staging.mkdir(parents=True, exist_ok=True)
        for name in SIDECAR_FILES:
            (staging / name).write_bytes(_resource_bytes(name))
        print(
            f"pi2py: installing Node sidecar dependencies into {target} (one-time)",
            file=sys.stderr,
        )
        _run_npm_ci(staging)
        (staging / ".complete").write_text("ok\n", encoding="utf-8")
        try:
            staging.rename(target)
        except OSError:
            if (target / ".complete").is_file() and _dir_matches_lock(target):
                _sync_script_if_stale(target)
                return target
            if target.exists():
                if not _looks_like_our_sidecar(target):
                    raise SidecarInstallError(
                        f"refusing to replace {target}: it exists but is not a "
                        "pi2py sidecar directory (missing sidecar.mjs/package.json). "
                        "Point PI2PY_SIDECAR_DIR at an empty or pi2py-owned directory."
                    ) from None
                shutil.rmtree(target, ignore_errors=True)
                staging.rename(target)
            else:
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target
