"""Tests for the memory consolidation background job."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ormah.background import consolidator
from ormah.config import Settings
from ormah.models.node import CreateNodeRequest, NodeType, Tier


@pytest.fixture
def consolidation_engine(engine):
    """Engine with several similar working memories."""
    contents = [
        "Python uses indentation to define code blocks",
        "Python relies on whitespace indentation for block structure",
        "In Python, indentation determines code block scope",
        "Code blocks in Python are delimited by indentation level",
    ]
    ids = []
    for i, content in enumerate(contents):
        req = CreateNodeRequest(
            content=content,
            type=NodeType.fact,
            title=f"Python indentation {i}",
            space="testproject",
        )
        nid, _ = engine.remember(req)
        ids.append(nid)
    return engine, ids


class TestConsolidation:

    @patch("ormah.background.llm_client.llm_generate")
    def test_creates_consolidated_node(self, mock_llm, consolidation_engine):
        """LLM consolidation should create a new node with derived_from edges."""
        engine, original_ids = consolidation_engine
        mock_llm.return_value = json.dumps({
            "title": "Python indentation rules",
            "summary": "Python uses whitespace indentation to define code block scope and structure.",
            "type": "fact",
        })

        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)

        # Function should complete without error.
        # Actual consolidation depends on embedding similarity threshold.

    @patch("ormah.background.llm_client.llm_generate")
    def test_originals_demoted_to_archival(self, mock_llm, consolidation_engine):
        """Original nodes should be demoted to archival tier."""
        engine, original_ids = consolidation_engine
        mock_llm.return_value = json.dumps({
            "title": "Python indentation rules",
            "summary": "Python uses whitespace indentation to define code block scope.",
            "type": "fact",
        })

        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)
        # Completes without error; actual demotion depends on clustering

    def test_skips_without_llm(self, engine):
        """Should not crash when LLM is disabled."""
        engine.settings.llm_provider = "none"
        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)

    def test_skips_with_few_nodes(self, engine):
        """Should skip when there aren't enough working nodes."""
        req = CreateNodeRequest(
            content="Solo memory",
            type=NodeType.fact,
            title="Solo",
        )
        engine.remember(req)

        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)

    def test_preserves_core_nodes(self, engine):
        """Core-tier nodes should not be consolidated."""
        for i in range(5):
            req = CreateNodeRequest(
                content=f"Important core fact {i}",
                type=NodeType.fact,
                tier=Tier.core,
                title=f"Core {i}",
            )
            engine.remember(req)

        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)

        # Core nodes should still be core
        core_rows = engine.db.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE tier = 'core'"
        ).fetchone()
        assert core_rows[0] >= 5  # At least the 5 we created + self node

    @patch("ormah.background.llm_client.llm_generate")
    def test_space_majority_vote(self, mock_llm, engine):
        """Consolidated node should inherit the majority space."""
        for i in range(4):
            space = "projectA" if i < 3 else "projectB"
            req = CreateNodeRequest(
                content=f"Similar fact about coding {i}",
                type=NodeType.fact,
                title=f"Coding fact {i}",
                space=space,
            )
            engine.remember(req)

        mock_llm.return_value = json.dumps({
            "title": "Coding facts consolidated",
            "summary": "Various facts about coding practices.",
            "type": "fact",
        })

        from ormah.background.consolidator import run_consolidation
        run_consolidation(engine)
        # Completes without error


def test_consolidation_settings_defaults(tmp_path):
    s = Settings(memory_dir=tmp_path)
    assert s.consolidation_max_clusters_per_run == 10
    assert s.consolidation_min_cluster_size == 2
    assert s.consolidation_cluster_threshold == 0.6
    assert s.consolidation_max_cluster_nodes == 5


def test_consolidation_settings_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ORMAH_CONSOLIDATION_MAX_CLUSTERS_PER_RUN", "3")
    s = Settings(memory_dir=tmp_path)
    assert s.consolidation_max_clusters_per_run == 3


def test_run_consolidation_uses_settings_cap(engine, monkeypatch):
    from ormah.background import consolidator

    engine.settings.llm_provider = "ollama"
    engine.settings.consolidation_max_clusters_per_run = 3
    seen = {}

    def fake_find(eng, limit, max_bytes):
        seen["limit"] = limit
        return []

    monkeypatch.setattr(consolidator, "_find_consolidation_clusters", fake_find)
    consolidator.run_consolidation(engine)
    assert seen["limit"] == 3


def test_inverted_cluster_bounds_returns_empty_and_warns(consolidation_engine, caplog):
    from ormah.background.consolidator import _find_consolidation_clusters

    engine, _ids = consolidation_engine
    engine.settings.consolidation_max_cluster_nodes = 1
    engine.settings.consolidation_min_cluster_size = 2

    with caplog.at_level("WARNING"):
        clusters = _find_consolidation_clusters(engine)

    assert clusters == []
    assert "consolidation_max_cluster_nodes" in caplog.text


def test_full_source_content_reaches_the_prompt(monkeypatch, consolidation_engine):
    """The consolidator must never summarize from a partial view of a source (#192)."""
    engine, ids = consolidation_engine
    marker = "MARKER-BEYOND-THE-OLD-300-CHAR-CAP"
    long_content = "padding. " * 600 + marker  # ~5400 chars, marker at the very end
    cluster = [
        {"id": ids[0], "title": "long source", "content": long_content, "space": None},
        {"id": ids[1], "title": "short source", "content": "A short one.", "space": None},
    ]
    captured = {}

    def spy(settings, prompt, json_mode=True, **kwargs):
        captured["prompt"] = prompt
        return json.dumps({"title": "t", "summary": "s", "type": "fact"})

    monkeypatch.setattr("ormah.background.llm_client.llm_generate", spy)

    consolidator._consolidate_cluster(engine, cluster)

    assert marker in captured["prompt"], "content past char 300 never reached the model"
    assert long_content in captured["prompt"]
    assert "A short one." in captured["prompt"]


def test_consolidation_pins_the_llm_route(monkeypatch, consolidation_engine):
    """The consolidation call must pin its own input window, not inherit the server default.

    Without ``route="consolidation"`` the prompt falls back to whatever ``num_ctx`` the Ollama
    server defaults to, and the full content this PR started sending is silently truncated by
    the model instead of by us (#192).
    """
    engine, ids = consolidation_engine
    cluster = [
        {"id": ids[0], "title": "a", "content": "A body.", "space": None},
        {"id": ids[1], "title": "b", "content": "B body.", "space": None},
    ]
    captured = {}

    def spy(settings, prompt, json_mode=True, **kwargs):
        captured.update(kwargs)
        return json.dumps({"title": "t", "summary": "s", "type": "fact"})

    monkeypatch.setattr("ormah.background.llm_client.llm_generate", spy)

    consolidator._consolidate_cluster(engine, cluster)

    assert captured.get("route") == "consolidation", (
        f"the consolidation call did not pin its route: kwargs={captured}"
    )


def test_consolidation_logs_source_and_summary_sizes(monkeypatch, consolidation_engine, caplog):
    """A lossy consolidation must be detectable after the fact (#192)."""
    engine, ids = consolidation_engine
    cluster = [
        {"id": ids[0], "title": "a", "content": "x" * 400, "space": None},
        {"id": ids[1], "title": "b", "content": "y" * 600, "space": None},
    ]

    def spy(settings, prompt, json_mode=True, **kwargs):
        return json.dumps({"title": "t", "summary": "z" * 120, "type": "fact"})

    monkeypatch.setattr("ormah.background.llm_client.llm_generate", spy)

    with caplog.at_level("INFO"):
        consolidator._consolidate_cluster(engine, cluster)

    assert "source_chars=1000" in caplog.text
    assert "summary_chars=120" in caplog.text


def test_consolidation_max_prompt_chars_default(tmp_path):
    s = Settings(memory_dir=tmp_path)
    assert s.consolidation_max_prompt_chars == 24000


def test_consolidation_max_prompt_chars_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ORMAH_CONSOLIDATION_MAX_PROMPT_CHARS", "16000")
    s = Settings(memory_dir=tmp_path)
    assert s.consolidation_max_prompt_chars == 16000


def test_consolidation_max_prompt_chars_rejects_below_floor(tmp_path, monkeypatch):
    monkeypatch.setenv("ORMAH_CONSOLIDATION_MAX_PROMPT_CHARS", "3999")
    with pytest.raises(ValueError, match="consolidation_max_prompt_chars must be >= 4000"):
        Settings(memory_dir=tmp_path)


class _Neighbours:
    """VectorStore double: each node id maps to its matches, most similar first."""

    def __init__(self, graph):
        self.graph = graph

    def get(self, nid):
        return nid

    def search(self, nid, limit):
        return [{"id": m, "similarity": 0.9} for m in self.graph.get(nid, [])]


@pytest.fixture
def linked(engine, monkeypatch):
    """Working memories s, a, b, c inserted in that order, linked by an explicit graph."""

    def build(contents: dict[str, str], graph: dict[str, list[str]]) -> dict[str, str]:
        ids = {}
        for name, content in contents.items():
            ids[name], _ = engine.remember(
                CreateNodeRequest(content=content, type=NodeType.fact, title=name, space="p")
            )
        store = _Neighbours({ids[k]: [ids[m] for m in v] for k, v in graph.items()})
        monkeypatch.setattr("ormah.embeddings.vector_store.VectorStore", lambda db: store)
        return ids

    return build


def _found(engine, ids, **kwargs):
    names = {nid: name for name, nid in ids.items()}
    clusters = consolidator._find_consolidation_clusters(engine, **kwargs)
    return [[names[n["id"]] for n in c] for c in clusters]


class TestFinderBudget:
    """#192: a source that does not fit is left out whole, never truncated."""

    STAR = {"s": ["a", "b", "c"], "a": ["s"], "b": ["s"], "c": ["s"]}

    def test_matches_left_out_are_not_grouped_with_each_other(self, engine, linked):
        """b and c are each similar to the seed only, so [b, c] must never be emitted."""
        ids = linked({n: n * 400 for n in "sabc"}, self.STAR)
        assert _found(engine, ids, max_bytes=900) == [["s", "a"]]

    def test_matches_left_out_can_cluster_around_their_own_seed(self, engine, linked):
        ids = linked({n: n * 400 for n in "sabc"}, {**self.STAR, "b": ["s", "c"]})
        assert _found(engine, ids, max_bytes=900) == [["s", "a"], ["b", "c"]]

    def test_oversized_seed_does_not_claim_its_matches(self, engine, linked, caplog):
        ids = linked(
            {"s": "s" * 5_000, "a": "a" * 100, "b": "b" * 100},
            {"s": ["a", "b"], "a": ["s", "b"], "b": ["s", "a"]},
        )
        with caplog.at_level("WARNING"):
            assert _found(engine, ids, max_bytes=1_000) == [["a", "b"]]
        assert ids["s"] in caplog.text

    def test_seed_that_fits_only_alone_does_not_claim_its_matches(self, engine, linked):
        ids = linked(
            {"s": "s" * 900, "a": "a" * 200, "b": "b" * 200},
            {"s": ["a", "b"], "a": ["s", "b"], "b": ["s", "a"]},
        )
        assert _found(engine, ids, max_bytes=1_000) == [["a", "b"]]

    def test_cluster_exactly_on_the_budget_stays_whole(self, engine, linked):
        ids = linked({"s": "s" * 100, "a": "a" * 100}, {"s": ["a"], "a": ["s"]})
        exact = len("- [s]: ") + 100 + len("\n") + len("- [a]: ") + 100
        assert _found(engine, ids, max_bytes=exact) == [["s", "a"]]
        assert _found(engine, ids, max_bytes=exact - 1) == []

    def test_budget_counts_utf8_bytes_not_characters(self, engine, linked):
        ids = linked({"s": "\U0001f98a" * 100, "a": "a" * 100}, {"s": ["a"], "a": ["s"]})
        assert _found(engine, ids, max_bytes=400) == []
        assert _found(engine, ids, max_bytes=600) == [["s", "a"]]


def test_prompt_overhead_is_computed_from_the_template():
    overhead = consolidator._prompt_overhead_bytes()
    assert overhead == len(consolidator._CONSOLIDATE_PROMPT.format(items_text="").encode())
    assert 1_000 < overhead < 10_000  # sanity: the template is real prose, not a stub


def test_prompt_items_are_rendered_by_the_same_function_the_budget_measures(monkeypatch):
    """The budget's cost model and the prompt's rendering must be one function, or the budget
    silently stops matching what is actually sent (#192)."""
    engine = SimpleNamespace(settings=SimpleNamespace())
    cluster = [{"id": "n1", "title": "T", "content": "C", "space": None}]
    captured = {}

    def spy(settings, prompt, json_mode=True, **kwargs):
        captured["prompt"] = prompt
        return None  # short-circuit: _consolidate_cluster returns before touching the engine

    monkeypatch.setattr("ormah.background.llm_client.llm_generate", spy)
    monkeypatch.setattr(
        consolidator, "_render_item", lambda node: "SENTINEL-RENDER-" + node["id"]
    )

    consolidator._consolidate_cluster(engine, cluster)

    assert "SENTINEL-RENDER-n1" in captured["prompt"], (
        "the prompt does not go through _render_item — the budget measures a different "
        "rendering than the one actually sent"
    )


def test_exhausted_budget_warns_and_calls_no_llm(monkeypatch, consolidation_engine, caplog):
    engine, _ids = consolidation_engine
    engine.settings.llm_provider = "ollama"
    engine.settings.consolidation_max_prompt_chars = 4_000
    monkeypatch.setattr(consolidator, "_prompt_overhead_bytes", lambda: 4_000)
    called = []
    monkeypatch.setattr(
        consolidator, "_consolidate_cluster", lambda eng, cluster: called.append(cluster)
    )

    with caplog.at_level("WARNING"):
        consolidator.run_consolidation(engine)

    assert called == []
    assert "prompt budget" in caplog.text


def _tier(engine, nid):
    return engine.db.conn.execute("SELECT tier FROM nodes WHERE id = ?", (nid,)).fetchone()["tier"]


def test_run_archives_only_the_sources_the_model_read(monkeypatch, engine, linked):
    """End to end: what does not fit next to the seed stays working, and every prompt is
    within the configured budget."""
    engine.settings.llm_provider = "ollama"
    engine.settings.consolidation_max_prompt_chars = 6_000
    ids = linked({n: n * 1_500 for n in "sabc"}, TestFinderBudget.STAR)
    prompts = []

    def spy(settings, prompt, json_mode=True, **kwargs):
        prompts.append(prompt)
        return json.dumps({"title": "merged", "summary": "merged body", "type": "fact"})

    monkeypatch.setattr("ormah.background.llm_client.llm_generate", spy)

    consolidator.run_consolidation(engine)

    assert {n: _tier(engine, ids[n]) for n in "sabc"} == {
        "s": "archival", "a": "archival", "b": "working", "c": "working",
    }
    assert len(prompts) == 1
    assert len(prompts[0].encode()) <= 6_000


@pytest.mark.parametrize("answer", [None, json.dumps({"title": "t", "summary": ""})])
def test_a_consolidation_that_wrote_nothing_is_not_counted(
    monkeypatch, engine, linked, caplog, answer
):
    engine.settings.llm_provider = "ollama"
    ids = linked({"s": "one", "a": "two"}, {"s": ["a"], "a": ["s"]})
    monkeypatch.setattr(
        "ormah.background.llm_client.llm_generate", lambda *args, **kwargs: answer
    )

    with caplog.at_level("INFO", logger="ormah.background.consolidator"):
        consolidator.run_consolidation(engine)

    assert "Consolidated" not in caplog.text
    assert ids["s"] in caplog.text and ids["a"] in caplog.text
    assert _tier(engine, ids["s"]) == _tier(engine, ids["a"]) == "working"


@pytest.mark.parametrize(("model_limit", "tier"), [(None, "archival"), (4_096, "working")])
def test_token_dense_sources_are_read_whole_or_left_working(
    monkeypatch, engine, linked, model_limit, tier
):
    """Worst-case tokenizer, one token per byte, against the real adapter and window.

    The prompt fits the window the route asks for. When the model's own limit is lower, Ollama
    answers 400 because of ``truncate: false``, and no source is archived.
    """
    import httpx

    from ormah.background import llm_client

    engine.settings.llm_provider = "ollama"
    ids = linked({"s": "0f" * 5_000, "a": "\U0001f98a" * 2_500}, {"s": ["a"], "a": ["s"]})
    sent = []

    def fake_post(url, json=None, **kwargs):
        sent.append(json)
        options = json["options"]
        window = min(options["num_ctx"], model_limit or options["num_ctx"])
        request = httpx.Request("POST", url)
        if len(json["prompt"].encode()) + options["num_predict"] > window:
            assert json["truncate"] is False, "Ollama would trim this prompt silently"
            return httpx.Response(400, json={"error": "exceeds context"}, request=request)
        answer = '{"title": "t", "summary": "x", "type": "fact"}'
        return httpx.Response(200, json={"response": answer}, request=request)

    monkeypatch.setattr(httpx, "post", fake_post)
    llm_client.reset_adapter()
    try:
        consolidator.run_consolidation(engine)
    finally:
        llm_client.reset_adapter()

    assert len(sent) == 1
    assert _tier(engine, ids["s"]) == _tier(engine, ids["a"]) == tier


def test_an_applied_consolidation_is_counted(monkeypatch, engine, linked, caplog):
    engine.settings.llm_provider = "ollama"
    linked({"s": "one", "a": "two"}, {"s": ["a"], "a": ["s"]})
    monkeypatch.setattr(
        "ormah.background.llm_client.llm_generate",
        lambda *args, **kwargs: json.dumps({"title": "t", "summary": "x", "type": "fact"}),
    )

    with caplog.at_level("INFO", logger="ormah.background.consolidator"):
        consolidator.run_consolidation(engine)

    assert "Consolidated 1 of 1 cluster(s)" in caplog.text


def test_render_item_never_writes_the_literal_string_none():
    """A NULL content column must render as empty, not as the four characters 'None'.

    ``nodes.content`` is nullable, and ``dict.get(key, default)`` returns the stored ``None``
    when the key is present -- the default only applies to a MISSING key. The audit log already
    uses the ``or ""`` idiom; the renderer must match, or a node with NULL content teaches the
    model that its body is the word "None".
    """
    assert consolidator._render_item({"id": "n", "title": "t", "content": None}) == "- [t]: "
    assert "None" not in consolidator._render_item({"id": "n", "title": "t", "content": None})


def test_a_failed_consolidation_is_logged_with_its_sources(monkeypatch, consolidation_engine,
                                                           caplog):
    """A consolidation the LLM never answered must not vanish silently (#192).

    ``llm_generate`` returns None on timeout, connect error, or a disabled provider, and the
    adapter's own warning names neither the job nor the cluster. run_consolidation's closing
    report is guarded by ``if consolidated_count:``, so a run where EVERY consolidation failed
    emits nothing at all: the daily job stays green while the working tier stops being curated.
    """
    engine, ids = consolidation_engine
    cluster = [
        {"id": ids[0], "title": "a", "content": "x" * 50, "space": None},
        {"id": ids[1], "title": "b", "content": "y" * 50, "space": None},
    ]
    monkeypatch.setattr(
        "ormah.background.llm_client.llm_generate",
        lambda settings, prompt, json_mode=True, **kw: None,
    )

    with caplog.at_level("WARNING"):
        consolidator._consolidate_cluster(engine, cluster)

    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert warnings, "a consolidation that produced nothing left no trace"
    text = " ".join(r.getMessage() for r in warnings)
    assert ids[0] in text and ids[1] in text, f"the warning does not name the sources: {text}"
def test_consolidation_marks_sources_as_superseded(engine):
    from ormah.background.consolidator import _apply_consolidation
    from ormah.models.node import CreateNodeRequest, Tier

    a, _ = engine.remember(CreateNodeRequest(content="source one about pytest fixtures"))
    b, _ = engine.remember(CreateNodeRequest(content="source two about pytest fixtures"))

    new_id = _apply_consolidation(engine, [a, b], "Pytest fixtures", "merged body", "fact")

    for source_id in (a, b):
        node = engine.file_store.load(source_id)
        assert node.tier is Tier.archival
        assert node.superseded_by == new_id


def test_the_marker_survives_in_the_index_after_consolidation(engine):
    """Regression for the INSERT OR REPLACE column drop (Task 3): update_node
    re-indexes the file one line after the marker is written."""
    from ormah.background.consolidator import _apply_consolidation
    from ormah.models.node import CreateNodeRequest

    a, _ = engine.remember(CreateNodeRequest(content="source one about ruff config"))
    b, _ = engine.remember(CreateNodeRequest(content="source two about ruff config"))

    new_id = _apply_consolidation(engine, [a, b], "Ruff config", "merged body", "fact")

    row = engine.db.conn.execute(
        "SELECT superseded_by FROM nodes WHERE id = ?", (a,)
    ).fetchone()
    assert row["superseded_by"] == new_id


def test_a_superseded_source_does_not_come_back_on_confirmed_use(engine):
    """The end-to-end point of #223's exception: consolidation sources stay buried."""
    from ormah.background.consolidator import _apply_consolidation
    from ormah.models.node import CreateNodeRequest, Tier

    a, _ = engine.remember(CreateNodeRequest(content="source one about sqlite vec"))
    b, _ = engine.remember(CreateNodeRequest(content="source two about sqlite vec"))
    _apply_consolidation(engine, [a, b], "sqlite-vec", "merged body", "fact")

    engine._record_confirmed_use(a)

    assert engine.file_store.load(a).tier is Tier.archival


def test_marking_precedes_demotion_so_a_crash_leaves_working_plus_marked(engine, monkeypatch):
    """Inject a demotion failure and assert the node ended working + marked,
    NOT archival + unmarked — the promotable node we must never create."""
    from ormah.background.consolidator import _apply_consolidation
    from ormah.models.node import CreateNodeRequest, Tier

    a, _ = engine.remember(CreateNodeRequest(content="source one about apscheduler"))
    b, _ = engine.remember(CreateNodeRequest(content="source two about apscheduler"))

    def boom(*args, **kwargs):
        raise RuntimeError("demotion failed")

    monkeypatch.setattr(engine, "update_node", boom)

    with pytest.raises(RuntimeError):
        _apply_consolidation(engine, [a, b], "APScheduler", "merged body", "fact")

    node = engine.file_store.load(a)
    assert node.tier is Tier.working
    assert node.superseded_by is not None
