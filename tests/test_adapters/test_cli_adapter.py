"""Tests for the CLI adapter."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from ormah.adapters.cli_adapter import main
from ormah.cli import main as installed_main


def _run_cli(args: list[str], monkeypatch, stdin_text: str | None = None, entry_point=main):
    """Run the CLI with given args, returning (exit_code, stdout, stderr)."""
    import io

    monkeypatch.setattr("sys.argv", ["ormah-cli"] + args)
    if stdin_text is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin_text))

    stdout = io.StringIO()
    stderr = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)

    exit_code = 0
    try:
        entry_point()
    except SystemExit as e:
        exit_code = e.code if e.code is not None else 0

    return exit_code, stdout.getvalue(), stderr.getvalue()


def _mock_response(data, status_code=200):
    """Create a mock httpx.Response."""
    return httpx.Response(
        status_code=status_code,
        json=data,
        request=httpx.Request("GET", "http://test"),
    )


# --- status ---


def test_status_ok(monkeypatch):
    def handler(request):
        return _mock_response({"status": "ok"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["status"], monkeypatch)
    assert code == 0
    assert "ok" in out


def test_status_with_jobs(monkeypatch):
    def handler(request):
        return _mock_response({
            "status": "ok",
            "jobs": {"auto_linker": {"state": "idle", "last_run": "2026-01-01T00:00:00"}}
        })

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["status"], monkeypatch)
    assert code == 0
    assert "auto_linker" in out
    assert "idle" in out


# --- recall ---


def test_recall_text(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["query"] == "graph clustering"
        return _mock_response({"text": "Found 2 memories"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["recall", "graph clustering"], monkeypatch)
    assert code == 0
    assert "Found 2 memories" in out


def test_recall_json(monkeypatch):
    response_data = {"text": "Found 1", "results": [{"id": "abc"}]}

    def handler(request):
        return _mock_response(response_data)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["recall", "test", "--json"], monkeypatch)
    assert code == 0
    parsed = json.loads(out)
    assert parsed["results"][0]["id"] == "abc"


def test_recall_with_limit_and_types(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["limit"] == 5
        assert body["types"] == ["fact", "decision"]
        return _mock_response({"text": "ok"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(
        ["recall", "query", "--limit", "5", "--types", "fact,decision"],
        monkeypatch,
    )
    assert code == 0


def test_recall_passes_space(monkeypatch):
    def handler(request):
        params = dict(request.url.params)
        assert params["default_space"] == "myproj"
        return _mock_response({"text": "ok"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(
        ["recall", "test", "--space", "myproj"],
        monkeypatch,
    )
    assert code == 0


# --- remember ---


def test_remember_basic(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["content"] == "test memory"
        assert body["type"] == "fact"
        assert body["tier"] == "working"
        return _mock_response({"text": "Stored.", "node_id": "abc123"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["remember", "test memory"], monkeypatch)
    assert code == 0
    assert "Stored" in out


def test_remember_all_flags(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["title"] == "My Title"
        assert body["type"] == "decision"
        assert body["tier"] == "core"
        assert body["tags"] == ["a", "b"]
        assert body["about_self"] is True
        assert body["space"] == "proj"
        return _mock_response({"text": "Stored."})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(
        [
            "remember", "content here",
            "--title", "My Title",
            "--type", "decision",
            "--tier", "core",
            "--tags", "a,b",
            "--about-self",
            "--space", "proj",
        ],
        monkeypatch,
    )
    assert code == 0


def test_remember_from_stdin(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["content"] == "piped content\n"
        return _mock_response({"text": "Stored."})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["remember", "-"], monkeypatch, stdin_text="piped content\n")
    assert code == 0


# --- ingest ---


def test_ingest_from_file(monkeypatch, tmp_path):
    log_file = tmp_path / "conv.log"
    log_file.write_text("User: Hello\nAssistant: Hi")

    def handler(request):
        body = json.loads(request.content)
        assert "Hello" in body["content"]
        return _mock_response({
            "extracted": 1,
            "memories": [{"title": "Greeting", "node_id": "abcd1234-0000"}],
        })

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["ingest", str(log_file)], monkeypatch)
    assert code == 0
    assert "Extracted 1" in out
    assert "Greeting" in out


def test_ingest_from_stdin(monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["content"] == "stdin conversation\n"
        return _mock_response({"extracted": 0})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["ingest", "-"], monkeypatch, stdin_text="stdin conversation\n")
    assert code == 0
    assert "No new memories" in out


def test_ingest_error_response(monkeypatch):
    def handler(request):
        return _mock_response({"status": "error", "result": "LLM failed"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter.resolve_space", lambda x: None)
    code, out, err = _run_cli(["ingest", "-"], monkeypatch, stdin_text="text")
    assert code == 1
    assert "LLM failed" in err


# --- node ---


def test_node_text(monkeypatch):
    def handler(request):
        assert "/agent/recall/abc-123" in str(request.url)
        return _mock_response({"text": "[fact] My memory\nContent here"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["node", "abc-123"], monkeypatch)
    assert code == 0
    assert "My memory" in out


def test_node_json(monkeypatch):
    response_data = {"text": "info", "node": {"id": "abc-123"}}

    def handler(request):
        return _mock_response(response_data)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["node", "abc-123", "--json"], monkeypatch)
    assert code == 0
    parsed = json.loads(out)
    assert parsed["node"]["id"] == "abc-123"

# --- outdated ---


def test_outdated(monkeypatch):
    def handler(request):
        assert "/agent/outdated/abc-123" in str(request.url)
        body = json.loads(request.content)
        assert body.get("reason") == "no longer valid"
        return _mock_response({"text": "Marked as outdated: abc-123"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["outdated", "abc-123", "--reason", "no longer valid"], monkeypatch)
    assert code == 0
    assert "Marked as outdated" in out


def test_outdated_no_reason(monkeypatch):
    def handler(request):
        assert "/agent/outdated/abc-123" in str(request.url)
        body = json.loads(request.content)
        assert body == {}
        return _mock_response({"text": "Marked as outdated: abc-123"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["outdated", "abc-123"], monkeypatch)
    assert code == 0


# --- stats ---


def test_stats_text(monkeypatch):
    def handler(request):
        url = str(request.url)
        if "/stats" in url:
            return _mock_response({
                "store": {
                    "total_nodes": 42,
                    "by_tier": {"core": 5, "working": 30, "archival": 7},
                    "total_edges": 18,
                },
                "usage": {"whispers_used_this_week": 7, "whispers_used_total": 42},
            })
        return _mock_response({}, status_code=404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["stats"], monkeypatch)
    assert code == 0
    assert "42" in out
    assert "18" in out
    assert "core: 5" in out
    assert "7" in out  # whispers_used_this_week


def test_stats_json(monkeypatch):
    def handler(request):
        url = str(request.url)
        if "/stats" in url:
            return _mock_response({
                "store": {
                    "total_nodes": 42,
                    "by_tier": {"core": 5},
                    "total_edges": 18,
                },
                "usage": {"whispers_used_this_week": 3, "whispers_used_total": 10},
            })
        return _mock_response({}, status_code=404)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["stats", "--json"], monkeypatch)
    assert code == 0
    parsed = json.loads(out)
    assert parsed["store"]["total_nodes"] == 42
    assert parsed["usage"]["whispers_used_this_week"] == 3


# --- error handling ---


def test_server_not_running(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["status"], monkeypatch)
    assert code == 1
    assert "not running" in err
    assert "ormah server start -d" in err


def test_http_error(monkeypatch):
    def handler(request):
        return _mock_response({"detail": "bad request"}, status_code=400)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    code, out, err = _run_cli(["status"], monkeypatch)
    assert code == 1
    assert "400" in err


# --- argparse ---


# --- whisper inject ---


def test_whisper_inject_returns_context(monkeypatch):
    def handler(request):
        assert request.method == "POST"
        body = json.loads(request.content)
        assert body["prompt"] == "graph clustering"
        assert body["space"] == "ormah"
        return _mock_response({"text": "# Relevant memories\n- clustering uses Louvain"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "ormah",
    )
    hook_input = json.dumps({"prompt": "graph clustering", "cwd": "/path/to/ormah", "session_id": "test"})
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    parsed = json.loads(out)
    assert parsed["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "Louvain" in parsed["hookSpecificOutput"]["additionalContext"]


def test_whisper_inject_empty_prompt(monkeypatch):
    hook_input = json.dumps({"prompt": "", "cwd": "/path/to/proj", "session_id": "test"})
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert out.strip() == ""


def test_whisper_inject_malformed_json(monkeypatch):
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text="not json")
    assert code == 0
    assert out.strip() == ""


def test_whisper_inject_server_down_warns_once_and_rearms(monkeypatch, tmp_path):
    cursor_file = tmp_path / "whisper-cursors.json"
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_FILE", cursor_file)
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_DIR", tmp_path)
    monkeypatch.setattr("ormah.config.settings.whisper_nudge_interval", 0)
    monkeypatch.setattr("ormah.config.settings.whisper_out_enabled", False)

    server_up = False

    def handler(request):
        if not server_up:
            raise httpx.ConnectError("Connection refused")
        return _mock_response({"text": ""})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )
    hook_input = json.dumps({"prompt": "hello", "cwd": "/path/to/proj", "session_id": "test"})

    # The first failure is visible to the user.
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    parsed = json.loads(out)
    assert "backend is unavailable" in parsed["systemMessage"]
    assert "ormah server start -d" in parsed["systemMessage"]

    # Repeated prompts during the same outage do not spam the session.
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert out.strip() == ""

    # A successful request clears the throttle so a later outage warns again.
    server_up = True
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert out.strip() == ""

    server_up = False
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert "systemMessage" in json.loads(out)


def test_whisper_inject_empty_context(monkeypatch):
    def handler(request):
        return _mock_response({"text": ""})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )
    # Isolate from real cursor file to prevent flaky nudge triggers
    monkeypatch.setattr("ormah.adapters.cli_adapter._load_cursors", lambda: {})
    monkeypatch.setattr("ormah.adapters.cli_adapter._save_cursors", lambda c: None)
    hook_input = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": "test"})
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert out.strip() == ""


def test_whisper_inject_no_cwd(monkeypatch):
    """When cwd is missing, space should be None (no space key in body)."""
    def handler(request):
        assert request.method == "POST"
        body = json.loads(request.content)
        assert "space" not in body
        assert body["prompt"] == "hello"
        return _mock_response({"text": "some context"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    hook_input = json.dumps({"prompt": "hello", "session_id": "test"})
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    parsed = json.loads(out)
    assert "additionalContext" in parsed["hookSpecificOutput"]


def test_whisper_inject_survives_space_detect_oserror(monkeypatch):
    """An OSError from the git probe falls back to the cwd basename, not a traceback."""
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return _mock_response({"text": "some context"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr("ormah.adapters.cli_adapter._load_cursors", lambda: {})
    monkeypatch.setattr("ormah.adapters.cli_adapter._save_cursors", lambda c: None)
    monkeypatch.setattr("subprocess.run", MagicMock(side_effect=PermissionError))
    hook_input = json.dumps({"prompt": "hello", "cwd": "/tmp/locked-dir", "session_id": "test"})
    code, out, err = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    assert captured[0]["space"] == "locked-dir"


# --- whisper inject nudge ---


def test_whisper_inject_nudge_at_interval(monkeypatch, tmp_path):
    """Nudge appears at the Nth prompt (default 10)."""
    cursor_file = tmp_path / "whisper-cursors.json"
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_FILE", cursor_file)
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_DIR", tmp_path)
    monkeypatch.setattr("ormah.config.settings.whisper_nudge_interval", 3)

    def handler(request):
        return _mock_response({"text": "some context"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )

    session_id = "nudge-test-session"
    hook_input = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": session_id})

    # Prompts 1 and 2 — no nudge
    for i in range(2):
        code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
        assert code == 0
        parsed = json.loads(out)
        assert "remember tool" not in parsed["hookSpecificOutput"]["additionalContext"]

    # Prompt 3 — nudge should appear
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" in parsed["hookSpecificOutput"]["additionalContext"]


def test_whisper_inject_nudge_disabled(monkeypatch, tmp_path):
    """Nudge never appears when interval is 0."""
    cursor_file = tmp_path / "whisper-cursors.json"
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_FILE", cursor_file)
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_DIR", tmp_path)
    monkeypatch.setattr("ormah.config.settings.whisper_nudge_interval", 0)

    def handler(request):
        return _mock_response({"text": "some context"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )

    hook_input = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": "disabled-test"})

    for _ in range(15):
        code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
        assert code == 0
        parsed = json.loads(out)
        assert "remember tool" not in parsed["hookSpecificOutput"]["additionalContext"]


def test_whisper_inject_nudge_resets_per_session(monkeypatch, tmp_path):
    """Each session_id gets its own counter."""
    cursor_file = tmp_path / "whisper-cursors.json"
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_FILE", cursor_file)
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_DIR", tmp_path)
    monkeypatch.setattr("ormah.config.settings.whisper_nudge_interval", 2)

    def handler(request):
        return _mock_response({"text": "some context"})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )

    # Session A: prompt 1
    hook_a = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": "session-a"})
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_a)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" not in parsed["hookSpecificOutput"]["additionalContext"]

    # Session B: prompt 1 — counter is independent
    hook_b = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": "session-b"})
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_b)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" not in parsed["hookSpecificOutput"]["additionalContext"]

    # Session A: prompt 2 — should trigger nudge (interval=2)
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_a)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" in parsed["hookSpecificOutput"]["additionalContext"]

    # Session B: prompt 2 — also triggers nudge independently
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_b)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" in parsed["hookSpecificOutput"]["additionalContext"]


def test_whisper_inject_nudge_on_empty_whisper(monkeypatch, tmp_path):
    """Nudge appears even when the server returns empty whisper context."""
    cursor_file = tmp_path / "whisper-cursors.json"
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_FILE", cursor_file)
    monkeypatch.setattr("ormah.adapters.cli_adapter._WHISPER_CURSOR_DIR", tmp_path)
    monkeypatch.setattr("ormah.config.settings.whisper_nudge_interval", 1)

    def handler(request):
        return _mock_response({"text": ""})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter._whisper_client",
        lambda: httpx.Client(transport=transport, base_url="http://test"),
    )
    monkeypatch.setattr(
        "ormah.adapters.cli_adapter.detect_space_from_dir",
        lambda path: "proj",
    )

    hook_input = json.dumps({"prompt": "hello", "cwd": "/path", "session_id": "empty-test"})
    code, out, _ = _run_cli(["whisper", "inject"], monkeypatch, stdin_text=hook_input)
    assert code == 0
    parsed = json.loads(out)
    assert "remember tool" in parsed["hookSpecificOutput"]["additionalContext"]


# --- whisper setup ---


def test_whisper_setup_local(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    code, out, err = _run_cli(["whisper", "setup"], monkeypatch)
    assert code == 0
    settings_path = tmp_path / ".claude" / "settings.local.json"
    assert settings_path.exists()
    data = json.loads(settings_path.read_text())
    assert "hooks" in data
    assert "UserPromptSubmit" in data["hooks"]
    hook = data["hooks"]["UserPromptSubmit"][0]["hooks"][0]
    assert "whisper inject" in hook["command"]
    assert hook["timeout"] == 10


def test_whisper_setup_global(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    code, out, err = _run_cli(["whisper", "setup", "--global"], monkeypatch)
    assert code == 0
    settings_path = fake_home / ".claude" / "settings.json"
    assert settings_path.exists()
    data = json.loads(settings_path.read_text())
    assert "hooks" in data


def test_whisper_setup_merges_existing(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    existing = {"preferredNotifChannel": "terminal", "other": True}
    (claude_dir / "settings.local.json").write_text(json.dumps(existing))

    code, out, err = _run_cli(["whisper", "setup"], monkeypatch)
    assert code == 0
    data = json.loads((claude_dir / "settings.local.json").read_text())
    assert data["other"] is True  # preserved
    assert "hooks" in data  # added


FOREIGN_PRE_TOOL_USE = [{"matcher": "Bash", "hooks": [{"type": "command", "command": "rtk hook claude"}]}]


@pytest.fixture(params=["global", "local"])
def whisper_setup_target(request, monkeypatch, tmp_path):
    """(argv, settings file) for each file `whisper setup` can write."""
    home, project = tmp_path / "home", tmp_path / "project"
    for directory in (home, project):
        (directory / ".claude").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    if request.param == "global":
        return ["whisper", "setup", "--global"], home / ".claude" / "settings.json"
    return ["whisper", "setup"], project / ".claude" / "settings.local.json"


def test_whisper_setup_preserves_foreign_hooks(monkeypatch, whisper_setup_target):
    argv, settings_path = whisper_setup_target
    foreign_prompt_hook = {"hooks": [{"type": "command", "command": "other-tool"}]}
    settings_path.write_text(json.dumps({
        "hooks": {"PreToolUse": FOREIGN_PRE_TOOL_USE, "UserPromptSubmit": [foreign_prompt_hook]},
    }))

    for _ in range(2):  # a re-run must not duplicate Ormah's own entry
        code, _out, _err = _run_cli(argv, monkeypatch)
        assert code == 0

    hooks = json.loads(settings_path.read_text())["hooks"]
    assert hooks["PreToolUse"] == FOREIGN_PRE_TOOL_USE
    assert hooks["UserPromptSubmit"][0] == foreign_prompt_hook
    assert len(hooks["UserPromptSubmit"]) == 2
    assert {"PreCompact", "SessionEnd"} <= hooks.keys()


@pytest.mark.parametrize("broken", ['{"theme": "dark", BROKEN', '["not", "an", "object"]'])
def test_whisper_setup_leaves_malformed_settings_unchanged(monkeypatch, whisper_setup_target, broken):
    argv, settings_path = whisper_setup_target
    settings_path.write_text(broken)

    code, out, _err = _run_cli(argv, monkeypatch)

    assert code == 1
    assert settings_path.read_text() == broken
    assert "Wrote hook config" not in out


def _enable_shipped_claude_plugin(home: Path) -> dict:
    """Enable the repo's own plugin at user scope; return the settings that enable it."""
    plugin_dir = Path(__file__).resolve().parents[2] / "integrations" / "claude-plugin"
    registry = home / ".claude" / "plugins" / "installed_plugins.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({
        "version": 2,
        "plugins": {"ormah@ormah": [{"scope": "user", "installPath": str(plugin_dir)}]},
    }))
    settings = {"enabledPlugins": {"ormah@ormah": True}, "hooks": {"PreToolUse": FOREIGN_PRE_TOOL_USE}}
    (home / ".claude" / "settings.json").write_text(json.dumps(settings))
    return settings


OLD_ORMAH_HOOK = {"hooks": [{"type": "command", "command": "/x/.venv/bin/ormah whisper inject"}]}


def _files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("local_settings", [
    None,
    json.dumps({"hooks": {"PreToolUse": FOREIGN_PRE_TOOL_USE, "UserPromptSubmit": [OLD_ORMAH_HOOK]}}),
    '{"theme": "dark", BROKEN',
    '["not", "an", "object"]',
])
def test_whisper_setup_changes_nothing_when_the_plugin_is_enabled(
    monkeypatch, tmp_path, whisper_setup_target, local_settings
):
    argv, _settings_path = whisper_setup_target
    home = tmp_path / "home"
    settings = _enable_shipped_claude_plugin(home)
    settings["hooks"]["UserPromptSubmit"] = [OLD_ORMAH_HOOK]
    (home / ".claude" / "settings.json").write_text(json.dumps(settings))
    if local_settings is not None:
        (tmp_path / "project" / ".claude" / "settings.local.json").write_text(local_settings)
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"ormah": {"command": "/custom/proxy"}}}))
    for kind in ("agents", "commands"):
        (home / ".claude" / kind).mkdir()
        (home / ".claude" / kind / "ormah-maintenance.md").write_text("custom")
    before = _files(tmp_path)

    code, out, _err = _run_cli(argv, monkeypatch)

    assert code == 0
    assert "nothing was changed" in out
    assert "--force" in out
    assert _files(tmp_path) == before


@pytest.mark.parametrize("entry_point", [main, installed_main])
def test_whisper_setup_force_writes_hooks_beside_the_plugin(
    monkeypatch, tmp_path, whisper_setup_target, entry_point
):
    argv, settings_path = whisper_setup_target
    settings = _enable_shipped_claude_plugin(tmp_path / "home")
    settings_path.write_text(json.dumps(settings))

    code, out, _err = _run_cli([*argv, "--force"], monkeypatch, entry_point=entry_point)

    assert code == 0
    assert "Wrote hook config" in out
    after = json.loads(settings_path.read_text())
    assert after["enabledPlugins"] == settings["enabledPlugins"]
    assert after["hooks"].keys() == {"PreToolUse", "UserPromptSubmit", "PreCompact", "SessionEnd"}
    assert after["hooks"]["PreToolUse"] == FOREIGN_PRE_TOOL_USE


@pytest.mark.parametrize("command", [
    "ormah whisper store && ./notify-team",
    "/x/bin/ormah-whisper-store && ./notify-team",
    "./notify&&/x/bin/ormah whisper store",
    "./notify;/x/bin/ormah whisper store",
    "./notify|/x/bin/ormah-whisper-store",
])
def test_whisper_setup_keeps_user_commands_that_start_with_ormah(
    monkeypatch, whisper_setup_target, command
):
    argv, settings_path = whisper_setup_target
    custom = {"hooks": [{"type": "command", "command": command}]}
    settings_path.write_text(json.dumps({"hooks": {"Stop": [custom], "SessionEnd": [custom]}}))

    code, _out, _err = _run_cli(argv, monkeypatch)

    assert code == 0
    hooks = json.loads(settings_path.read_text())["hooks"]
    assert hooks["Stop"] == [custom]
    assert hooks["SessionEnd"][0] == custom


# --- argparse ---


def test_no_command(monkeypatch):
    code, out, err = _run_cli([], monkeypatch)
    assert code == 2  # argparse exits with 2 for missing required args
