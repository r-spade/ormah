"""Tests for LLM-based duplicate consolidation in duplicate_merger."""

from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest

from ormah.models.node import CreateNodeRequest, NodeType

_LLM_PATCH = "ormah.background.llm_client.llm_generate"


def _create_pair(engine, title_a="Python language", content_a="Python is a programming language.",
                 title_b="Python lang", content_b="Python is a popular programming language.",
                 node_type=NodeType.fact):
    """Helper: create two similar nodes and return their IDs."""
    id_a, _ = engine.remember(
        CreateNodeRequest(content=content_a, type=node_type, title=title_a, tags=["test"]),
        agent_id="test",
    )
    id_b, _ = engine.remember(
        CreateNodeRequest(content=content_b, type=node_type, title=title_b, tags=["test"]),
        agent_id="test",
    )
    return id_a, id_b


def _reset_adapter():
    from ormah.background.llm_client import reset_adapter
    reset_adapter()


def test_llm_confirms_duplicate_auto_merge(engine):
    """LLM confirms duplicate -> auto-merge with merged content."""
    id_a, id_b = _create_pair(engine)

    llm_response = json.dumps({
        "is_duplicate": True,
        "merged_title": "Python Programming Language",
        "merged_content": "Python is a popular programming language used widely.",
        "reason": "Both describe Python as a programming language.",
    })

    # Force auto-merge threshold low so the pair qualifies
    engine.settings.auto_merge_threshold = 0.0
    engine.settings.llm_provider = "ollama"
    _reset_adapter()

    with patch(_LLM_PATCH, return_value=llm_response):
        from ormah.background.duplicate_merger import run_duplicate_detection
        run_duplicate_detection(engine)

    # One of the two nodes should have been removed; the kept one should
    # have the LLM-generated content.
    kept = engine.file_store.load(id_a) or engine.file_store.load(id_b)
    assert kept is not None
    assert kept.content == "Python is a popular programming language used widely."
    assert kept.title == "Python Programming Language"


def test_llm_rejects_duplicate_no_merge(engine):
    """LLM rejects duplicate -> no merge or proposal despite high composite score."""
    id_a, id_b = _create_pair(engine)

    llm_response = json.dumps({
        "is_duplicate": False,
        "merged_title": "",
        "merged_content": "",
        "reason": "These describe different aspects of Python.",
    })

    engine.settings.auto_merge_threshold = 0.0
    engine.settings.llm_provider = "ollama"
    _reset_adapter()

    with patch(_LLM_PATCH, return_value=llm_response):
        from ormah.background.duplicate_merger import run_duplicate_detection
        run_duplicate_detection(engine)

    # Both nodes should still exist
    assert engine.file_store.load(id_a) is not None
    assert engine.file_store.load(id_b) is not None


def test_llm_unavailable_skips_merge(engine):
    """LLM returns None -> pair is skipped, both nodes survive, no proposals."""
    id_a, id_b = _create_pair(engine)

    engine.settings.auto_merge_threshold = 0.0
    engine.settings.llm_provider = "ollama"
    _reset_adapter()

    with patch(_LLM_PATCH, return_value=None):
        from ormah.background.duplicate_merger import run_duplicate_detection
        run_duplicate_detection(engine)

    # Both nodes should still exist
    assert engine.file_store.load(id_a) is not None
    assert engine.file_store.load(id_b) is not None

    # No proposals
    proposals = engine.db.conn.execute(
        "SELECT * FROM proposals WHERE type = 'merge' AND status = 'pending'"
    ).fetchall()
    assert len(proposals) == 0


def test_llm_disabled_skips_detection(engine):
    """With llm_provider='none', LLM is never called."""
    id_a, id_b = _create_pair(engine)

    engine.settings.auto_merge_threshold = 0.0
    engine.settings.llm_provider = "none"
    _reset_adapter()

    mock_llm = MagicMock()
    with patch(_LLM_PATCH, mock_llm):
        from ormah.background.duplicate_merger import run_duplicate_detection
        run_duplicate_detection(engine)

    mock_llm.assert_not_called()


def test_merged_content_stored_in_proposal(engine):
    """For medium-confidence pairs, proposal contains merged content preview."""
    id_a, id_b = _create_pair(engine)

    llm_response = json.dumps({
        "is_duplicate": True,
        "merged_title": "Python Programming Language",
        "merged_content": "Python is a popular programming language used widely.",
        "reason": "Both describe Python as a programming language.",
    })

    # Set threshold high so pair goes to proposal instead of auto-merge
    engine.settings.auto_merge_threshold = 0.99
    engine.settings.llm_provider = "ollama"
    _reset_adapter()

    with patch(_LLM_PATCH, return_value=llm_response):
        from ormah.background.duplicate_merger import run_duplicate_detection
        run_duplicate_detection(engine)

    # Both nodes should still exist (no auto-merge)
    assert engine.file_store.load(id_a) is not None
    assert engine.file_store.load(id_b) is not None

    # A proposal should have been created with merged content preview
    proposals = engine.db.conn.execute(
        "SELECT * FROM proposals WHERE type = 'merge' AND status = 'pending'"
    ).fetchall()
    assert len(proposals) >= 1

    proposal = proposals[0]
    assert "Merged content preview:" in proposal["proposed_action"]
    assert "Python Programming Language" in proposal["proposed_action"]
    assert "Python is a popular programming language used widely." in proposal["proposed_action"]
    assert "Both describe Python" in proposal["reason"]


_VALID_VERDICT = {
    "is_duplicate": True,
    "merged_title": "Python Programming Language",
    "merged_content": "Python is a popular programming language used widely.",
    "reason": "Both describe Python as a programming language.",
}


def _assert_invalid_verdict_is_retried(engine, caplog, invalid_response: str):
    """An invalid verdict changes nothing, and the next run judges the pair again."""
    from ormah.background.duplicate_merger import run_duplicate_detection

    id_a, id_b = _create_pair(engine)
    engine.settings.auto_merge_threshold = 0.0
    engine.settings.llm_provider = "ollama"
    _reset_adapter()

    with patch(_LLM_PATCH, return_value=invalid_response) as llm:
        run_duplicate_detection(engine)

    llm.assert_called_once()
    # An aborted run also leaves both nodes intact, but skips every remaining pair.
    assert "Duplicate detection failed" not in caplog.text
    assert engine.file_store.load(id_a).content == "Python is a programming language."
    assert engine.file_store.load(id_b).content == "Python is a popular programming language."
    assert engine.db.conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] == 0

    with patch(_LLM_PATCH, return_value=json.dumps(_VALID_VERDICT)):
        run_duplicate_detection(engine)

    remaining = [n for n in (engine.file_store.load(id_a), engine.file_store.load(id_b)) if n]
    assert [n.content for n in remaining] == [_VALID_VERDICT["merged_content"]]


@pytest.mark.parametrize("value", ["false", "no", "true", 1, ["x"], {"a": 1}])
def test_truthy_non_boolean_is_duplicate_does_not_merge(engine, caplog, value):
    _assert_invalid_verdict_is_retried(
        engine, caplog, json.dumps({**_VALID_VERDICT, "is_duplicate": value})
    )


@pytest.mark.parametrize("field", ["merged_title", "merged_content", "reason"])
@pytest.mark.parametrize("value", [None, "", "  ", 7])
def test_duplicate_verdict_without_usable_text_does_not_merge(engine, caplog, field, value):
    _assert_invalid_verdict_is_retried(engine, caplog, json.dumps({**_VALID_VERDICT, field: value}))


def test_duplicate_verdict_with_no_other_key_does_not_merge(engine, caplog):
    _assert_invalid_verdict_is_retried(engine, caplog, json.dumps({"is_duplicate": True}))


@pytest.mark.parametrize("response", ['["is_duplicate"]', '"is_duplicate"'])
def test_non_object_verdict_does_not_merge(engine, caplog, response):
    _assert_invalid_verdict_is_retried(engine, caplog, response)
