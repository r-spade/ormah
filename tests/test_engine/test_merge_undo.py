"""Tests for execute_merge and undo_merge operations."""

from __future__ import annotations

import pytest

from ormah.models.node import (
    ConnectRequest,
    CreateNodeRequest,
    EdgeType,
    NodeType,
    UpdateNodeRequest,
)


def _create_node(engine, title="Test", content="Test content", node_type=NodeType.fact, **kwargs):
    """Helper to create a node, returns (id, slug)."""
    req = CreateNodeRequest(content=content, type=node_type, title=title, tags=["test"], **kwargs)
    return engine.remember(req, agent_id="test")


# --- Basic merge ---

def test_merge_keeps_higher_tier_node(engine):
    """When merging nodes of different tiers, the higher-tier node is kept."""
    id_a, _ = _create_node(engine, title="Core fact", content="Important info")
    id_b, _ = _create_node(engine, title="Working fact", content="Less important info")

    # Promote node A to core
    node_a = engine.file_store.load(id_a)
    from ormah.models.node import Tier
    node_a.tier = Tier.core
    engine.file_store.save(node_a)
    engine.db.conn.execute("UPDATE nodes SET tier = 'core' WHERE id = ?", (id_a,))
    engine.db.conn.commit()

    result = engine.execute_merge(id_a, id_b)

    assert id_a in result
    assert "kept" in result
    assert engine.file_store.load(id_a) is not None
    assert engine.file_store.load(id_b) is None


def test_merge_keeps_longer_content_same_tier(engine):
    """When tiers match, the node with more content is kept."""
    id_a, _ = _create_node(engine, title="Short", content="Short.")
    id_b, _ = _create_node(engine, title="Long", content="This is a much longer description with detail.")

    engine.execute_merge(id_a, id_b)

    assert engine.file_store.load(id_b) is not None
    assert engine.file_store.load(id_a) is None


def test_merge_applies_llm_content(engine):
    """Merged content/title from LLM is applied to the kept node."""
    id_a, _ = _create_node(engine, title="Python", content="Python is a language.")
    id_b, _ = _create_node(engine, title="Python lang", content="Python is popular.")

    engine.execute_merge(
        id_a, id_b,
        merged_content="Python is a popular programming language.",
        merged_title="Python Programming Language",
    )

    kept = engine.file_store.load(id_a) or engine.file_store.load(id_b)
    assert kept is not None
    assert kept.content == "Python is a popular programming language."
    assert kept.title == "Python Programming Language"


def test_merge_combines_tags(engine):
    """Tags from the removed node are merged into the kept node."""
    id_a, _ = _create_node(engine, title="A", content="Content A long enough")
    id_b, _ = _create_node(engine, title="B", content="Content B")

    # Add unique tags to B
    node_b = engine.file_store.load(id_b)
    node_b.tags.append("unique-tag")
    engine.file_store.save(node_b)

    engine.execute_merge(id_a, id_b)

    kept = engine.file_store.load(id_a)
    assert kept is not None
    assert "unique-tag" in kept.tags


# --- Edge remapping ---

def test_merge_remaps_edges(engine):
    """Edges from the removed node are remapped to the kept node."""
    id_a, _ = _create_node(engine, title="Kept", content="This node will be kept because longer")
    id_b, _ = _create_node(engine, title="Removed", content="Shorter content")
    id_c, _ = _create_node(engine, title="Neighbor", content="A neighbor node")

    # Create edge: B -> C
    engine.connect(ConnectRequest(
        source_id=id_b, target_id=id_c, edge=EdgeType.supports, weight=0.8
    ))

    engine.execute_merge(id_a, id_b)

    # Edge should now be A -> C (remapped)
    edges = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_a, id_c),
    ).fetchall()
    assert len(edges) >= 1


def test_merge_skips_self_loop_edges(engine):
    """When remapping creates a self-loop, the edge is dropped."""
    id_a, _ = _create_node(engine, title="A", content="Longer content for keeping")
    id_b, _ = _create_node(engine, title="B", content="Short content")

    # Create edge: B -> A (after merge, would become A -> A)
    engine.connect(ConnectRequest(
        source_id=id_b, target_id=id_a, edge=EdgeType.related_to, weight=0.5
    ))

    engine.execute_merge(id_a, id_b)

    # No self-loop should exist
    self_loops = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ?",
        (id_a, id_a),
    ).fetchall()
    assert len(self_loops) == 0


def test_merge_skips_duplicate_edges(engine):
    """When remapping would duplicate an existing edge, it's skipped."""
    id_a, _ = _create_node(engine, title="A", content="Longer content for keeping")
    id_b, _ = _create_node(engine, title="B", content="Short content")
    id_c, _ = _create_node(engine, title="C", content="Neighbor node content")

    # Both A and B have supports edges to C
    engine.connect(ConnectRequest(
        source_id=id_a, target_id=id_c, edge=EdgeType.supports, weight=0.9
    ))
    engine.connect(ConnectRequest(
        source_id=id_b, target_id=id_c, edge=EdgeType.supports, weight=0.7
    ))

    engine.execute_merge(id_a, id_b)

    # Should only have one supports edge from A to C (not two)
    edges = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_a, id_c),
    ).fetchall()
    assert len(edges) == 1


# --- Merge history ---

def test_merge_creates_history_entry(engine):
    """execute_merge creates a record in merge_history."""
    id_a, _ = _create_node(engine, title="A", content="Content A")
    id_b, _ = _create_node(engine, title="B", content="Content B")

    engine.execute_merge(id_a, id_b)

    merges = engine.list_merges()
    assert len(merges) == 1
    assert merges[0]["undone_at"] is None


# --- Undo merge ---

def test_undo_restores_removed_node(engine):
    """Undoing a merge restores the removed node."""
    id_a, _ = _create_node(engine, title="A", content="Longer content for keeping")
    id_b, _ = _create_node(engine, title="B", content="Short content")

    original_b = engine.file_store.load(id_b)

    engine.execute_merge(id_a, id_b)
    assert engine.file_store.load(id_b) is None

    merge = engine.list_merges()[0]
    engine.undo_merge(merge["id"])

    restored = engine.file_store.load(id_b)
    assert restored is not None
    assert restored.content == original_b.content
    assert restored.title == original_b.title


def test_undo_restores_original_edges(engine):
    """Undoing a merge restores the removed node's original edges."""
    id_a, _ = _create_node(engine, title="A", content="Longer content for keeping")
    id_b, _ = _create_node(engine, title="B", content="Short content")
    id_c, _ = _create_node(engine, title="C", content="Neighbor node content")

    # Create edge: B -> C
    engine.connect(ConnectRequest(
        source_id=id_b, target_id=id_c, edge=EdgeType.supports, weight=0.8
    ))

    engine.execute_merge(id_a, id_b)

    merge = engine.list_merges()[0]
    engine.undo_merge(merge["id"])

    # Original edge B -> C should be restored
    edges = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_b, id_c),
    ).fetchall()
    assert len(edges) >= 1


def test_undo_removes_remapped_edges(engine):
    """Undoing a merge removes edges that were remapped during the merge."""
    id_a, _ = _create_node(engine, title="A", content="Longer content for keeping")
    id_b, _ = _create_node(engine, title="B", content="Short content")
    id_c, _ = _create_node(engine, title="C", content="Neighbor node content")

    # Create edge: B -> C (will be remapped to A -> C during merge)
    engine.connect(ConnectRequest(
        source_id=id_b, target_id=id_c, edge=EdgeType.supports, weight=0.8
    ))

    # Verify no A -> C supports edge before merge
    pre_edges = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_a, id_c),
    ).fetchall()
    assert len(pre_edges) == 0

    engine.execute_merge(id_a, id_b)

    # A -> C should exist after merge (remapped)
    post_edges = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_a, id_c),
    ).fetchall()
    assert len(post_edges) >= 1

    merge = engine.list_merges()[0]
    engine.undo_merge(merge["id"])

    # Remapped A -> C should be gone
    after_undo = engine.db.conn.execute(
        "SELECT * FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'supports'",
        (id_a, id_c),
    ).fetchall()
    assert len(after_undo) == 0


def test_undo_prefix_match(engine):
    """undo_merge supports prefix matching on merge IDs."""
    id_a, _ = _create_node(engine, title="A", content="Content A")
    id_b, _ = _create_node(engine, title="B", content="Content B")

    engine.execute_merge(id_a, id_b)

    merge = engine.list_merges()[0]
    prefix = merge["id"][:8]
    result = engine.undo_merge(prefix)

    assert "Undone" in result


def test_double_undo_rejected(engine):
    """Undoing an already-undone merge returns an error."""
    id_a, _ = _create_node(engine, title="A", content="Content A")
    id_b, _ = _create_node(engine, title="B", content="Content B")

    engine.execute_merge(id_a, id_b)

    merge = engine.list_merges()[0]
    engine.undo_merge(merge["id"])

    result = engine.undo_merge(merge["id"])
    assert "already undone" in result


def test_undo_marks_undone_at(engine):
    """After undo, the merge_history entry has undone_at set."""
    id_a, _ = _create_node(engine, title="A", content="Content A")
    id_b, _ = _create_node(engine, title="B", content="Content B")

    engine.execute_merge(id_a, id_b)

    merge = engine.list_merges()[0]
    engine.undo_merge(merge["id"])

    updated = engine.list_merges()[0]
    assert updated["undone_at"] is not None


# --- Error cases ---

def test_merge_missing_node_returns_error(engine):
    """Merging with a non-existent node returns an error string."""
    id_a, _ = _create_node(engine, title="A", content="Content A")

    result = engine.execute_merge(id_a, "nonexistent-id")
    assert "not found" in result


def test_undo_missing_merge_returns_error(engine):
    """Undoing a non-existent merge returns an error string."""
    result = engine.undo_merge("nonexistent-id")
    assert "not found" in result


# --- about_self label ---

_LONG = "The kept node wins because its content is the longer one of the two."


def _labelled(engine, content, *, ingested, node_type=NodeType.fact, about_self=True):
    node_id, _ = engine.remember(CreateNodeRequest(
        content=content,
        type=node_type,
        about_self=about_self,
        tags=["auto-ingested"] if ingested else [],
    ))
    return node_id


def _self_label(engine, node_id):
    """(has the tag, has the defines edge from self)."""
    edge = engine.db.conn.execute(
        "SELECT 1 FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'defines'",
        (engine.user_node_id, node_id),
    ).fetchone()
    return "about_self" in engine.file_store.load(node_id).tags, edge is not None


@pytest.mark.parametrize(
    "kept_type, removed_ingested, carried",
    [
        (NodeType.fact, True, False),
        (NodeType.fact, False, True),
        (NodeType.preference, True, True),
        (NodeType.person, True, True),
    ],
)
@pytest.mark.parametrize("kept_ingested", [True, False])
def test_merge_carries_the_self_label_only_when_it_is_valid(
    engine, kept_type, removed_ingested, carried, kept_ingested
):
    kept = _labelled(
        engine, _LONG, ingested=kept_ingested, node_type=kept_type, about_self=False
    )
    removed = _labelled(engine, "Short.", ingested=removed_ingested)

    engine.execute_merge(kept, removed)

    assert engine.file_store.load(removed) is None
    assert _self_label(engine, kept) == (carried, carried)
    engine.builder.full_rebuild()  # the markdown must agree with the index
    assert _self_label(engine, kept) == (carried, carried)


@pytest.mark.parametrize("node_type", [NodeType.fact, NodeType.preference])
def test_merge_leaves_an_explicit_label_on_the_kept_node(engine, node_type):
    """Also after a second merge: absorbing an ingested node must not void the label."""
    kept = _labelled(engine, _LONG, ingested=False, node_type=node_type)
    removed = _labelled(engine, "Short.", ingested=True)

    engine.execute_merge(kept, removed)
    assert _self_label(engine, kept) == (True, True)

    longer = _labelled(engine, _LONG * 2, ingested=True, about_self=False)
    engine.execute_merge(kept, longer)
    assert _self_label(engine, longer) == (True, True)


@pytest.mark.parametrize("removed_labelled", [True, False])
def test_merge_drops_an_invalid_label_from_the_kept_node(engine, removed_labelled):
    kept = _labelled(engine, _LONG, ingested=True)
    removed = _labelled(engine, "Short.", ingested=True, about_self=removed_labelled)
    assert _self_label(engine, kept) == (True, True)

    engine.execute_merge(kept, removed)

    assert engine.file_store.load(removed) is None
    assert _self_label(engine, kept) == (False, False)
    engine.builder.full_rebuild()
    assert _self_label(engine, kept) == (False, False)


def test_a_label_carried_from_an_ingested_node_stays_marked_as_ingested(engine):
    preference = _labelled(
        engine, _LONG, ingested=False, node_type=NodeType.preference, about_self=False
    )
    removed = _labelled(engine, "Short.", ingested=True)
    engine.execute_merge(preference, removed)

    fact = _labelled(engine, _LONG * 2, ingested=False, about_self=False)
    engine.execute_merge(preference, fact)

    assert _self_label(engine, fact) == (False, False)


@pytest.mark.parametrize("only", ["tag", "edge"])
def test_merge_carries_tag_and_edge_together_when_the_source_has_only_one(engine, only):
    kept = _labelled(engine, _LONG, ingested=False, about_self=False)
    removed, _ = engine.remember(CreateNodeRequest(
        content="Short.", tags=["about_self"] if only == "tag" else []
    ))
    if only == "edge":
        engine.connect(ConnectRequest(
            source_id=engine.user_node_id, target_id=removed, edge=EdgeType.defines
        ))

    engine.execute_merge(kept, removed)

    assert _self_label(engine, kept) == (True, True)
    engine.builder.full_rebuild()
    assert _self_label(engine, kept) == (True, True)


@pytest.mark.parametrize("on_kept", [True, False])
def test_merge_carries_a_self_edge_that_only_the_markdown_still_has(engine, on_kept):
    kept = _labelled(engine, _LONG, ingested=False, about_self=False)
    removed = _labelled(engine, "Short.", ingested=False, about_self=False)
    linked = kept if on_kept else removed
    engine.connect(ConnectRequest(
        source_id=engine.user_node_id, target_id=linked, edge=EdgeType.defines
    ))
    engine.update_node(linked, UpdateNodeRequest(title="Edited"))
    self_node = engine.file_store.load(engine.user_node_id)
    assert (linked, EdgeType.defines) in {(c.target, c.edge) for c in self_node.connections}

    engine.execute_merge(kept, removed)

    assert engine.file_store.load(removed) is None
    assert _self_label(engine, kept) == (True, True)
    engine.builder.full_rebuild()
    assert _self_label(engine, kept) == (True, True)


def test_a_dropped_self_edge_does_not_return_through_another_edge_from_self(engine):
    """The markdown rewrite for that other edge must not retarget the defines entry."""
    kept = _labelled(engine, _LONG, ingested=False, about_self=False)
    removed = _labelled(engine, "Short.", ingested=True)
    engine.connect(ConnectRequest(
        source_id=engine.user_node_id, target_id=removed, edge=EdgeType.related_to
    ))

    engine.execute_merge(kept, removed)
    engine.builder.full_rebuild()

    assert _self_label(engine, kept) == (False, False)
    self_node = engine.file_store.load(engine.user_node_id)
    assert (kept, EdgeType.related_to) in {(c.target, c.edge) for c in self_node.connections}


def test_merging_into_the_self_node_does_not_label_it(engine):
    removed = _labelled(engine, "User's name is Alice.", ingested=False)

    engine.execute_merge(engine.user_node_id, removed)

    assert engine.file_store.load(removed) is None
    assert _self_label(engine, engine.user_node_id) == (False, False)


@pytest.mark.parametrize("self_first", [True, False])
def test_merge_keeps_the_self_node_even_when_the_other_node_ranks_higher(engine, self_first):
    self_id = engine.user_node_id
    other_label = _labelled(engine, "Prefers tabs.", ingested=False, node_type=NodeType.preference)
    person = _labelled(
        engine,
        engine.file_store.load(self_id).content + " " + _LONG,
        ingested=True,
        node_type=NodeType.person,
    )
    assert engine.file_store.load(person).tier == engine.file_store.load(self_id).tier

    engine.execute_merge(*((self_id, person) if self_first else (person, self_id)))

    assert engine.file_store.load(self_id) is not None
    assert engine.file_store.load(person) is None
    assert _self_label(engine, other_label) == (True, True)
    engine.builder.full_rebuild()
    assert _self_label(engine, other_label) == (True, True)
