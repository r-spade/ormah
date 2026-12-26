"""Shared space detection for CLI and MCP adapters."""

from __future__ import annotations

import os

from ormah.space_detect import detect_space_from_dir


def detect_space_from_cwd() -> str | None:
    """Detect the project space from the current working directory.

    Tries git repo basename first, falls back to cwd basename.
    Returns None if running from the home directory or one of its ancestors.
    """
    return detect_space_from_dir(os.getcwd())


def resolve_space(explicit: str | None = None) -> str | None:
    """Resolve space: explicit flag > ORMAH_SPACE env > cwd detection."""
    if explicit:
        return explicit
    env_space = os.environ.get("ORMAH_SPACE")
    if env_space:
        return env_space
    return detect_space_from_cwd()
