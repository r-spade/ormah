"""Detect the project space of a directory, for adapters and background jobs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def detect_space_from_dir(path: str) -> str | None:
    """Detect the project space from an explicit directory path.

    Tries git repo basename first, falls back to directory basename.
    Returns None if the path is the home directory or one of its ancestors (root included).
    """
    path = os.path.realpath(path)

    # Don't auto-detect space for home directory or any folder above it
    home = os.path.realpath(os.path.expanduser("~"))
    if Path(home).is_relative_to(path):
        return None

    # Try git repo root basename
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=path,
        )
        repo_root = result.stdout.strip()
        # A dotfiles repo at home would claim every folder under it.
        if result.returncode == 0 and repo_root and os.path.realpath(repo_root) != home:
            return os.path.basename(repo_root)
    except (subprocess.TimeoutExpired, OSError):
        pass

    # Fall back to directory basename
    return os.path.basename(path)
