"""The Claude plugin's shell wrappers pick which local Ormah runtime runs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

BIN = Path(__file__).resolve().parents[1] / "integrations" / "claude-plugin" / "bin"
WRAPPERS = {
    "ormah-mcp": "mcp",
    "ormah-whisper-inject": "whisper inject",
    "ormah-whisper-store": "whisper store",
}


def _fake_ormah(bin_dir: Path, name: str) -> None:
    """An ``ormah`` that reports itself, its arguments, and the ``ormah`` its children would find."""
    bin_dir.mkdir(parents=True)
    ormah = bin_dir / "ormah"
    ormah.write_text(f'#!/bin/sh\necho "{name}: $*"\ncommand -v ormah\n')
    ormah.chmod(0o755)


def _run(wrapper: str, home: Path, *path_dirs: Path) -> subprocess.CompletedProcess:
    path = ":".join([*map(str, path_dirs), "/usr/bin", "/bin"])
    return subprocess.run(
        [str(BIN / wrapper)], env={"HOME": str(home), "PATH": path},
        capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_installed_runtime_wins_over_a_project_venv_on_path(wrapper, tmp_path):
    installed, venv = tmp_path / "home" / ".local" / "bin", tmp_path / "worktree" / ".venv" / "bin"
    _fake_ormah(installed, "installed")
    _fake_ormah(venv, "venv")

    result = _run(wrapper, tmp_path / "home", venv)

    # The second line matters too: `whisper inject` starts `whisper store` through PATH.
    assert result.stdout.splitlines() == [f"installed: {WRAPPERS[wrapper]}", f"{installed}/ormah"]


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_runtime_elsewhere_on_path_is_still_found(wrapper, tmp_path):
    _fake_ormah(tmp_path / "brew", "brew")

    result = _run(wrapper, tmp_path / "home", tmp_path / "brew")

    assert result.stdout.splitlines()[0] == f"brew: {WRAPPERS[wrapper]}"


@pytest.mark.parametrize(("wrapper", "code"), [
    ("ormah-mcp", 1), ("ormah-whisper-inject", 0), ("ormah-whisper-store", 0),
])
def test_missing_runtime_keeps_its_exit_code(wrapper, code, tmp_path):
    result = _run(wrapper, tmp_path / "home")

    assert (result.returncode, result.stdout) == (code, "")
