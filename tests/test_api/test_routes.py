"""Tests for API routes."""

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ormah.api.routes_admin import router as admin_router
from ormah.api.routes_agent import router as agent_router
from ormah.api.routes_stats import router as stats_router
from ormah.api.routes_ui import router as ui_router
from ormah.background.maintenance_manager import MaintenanceManager
from ormah.config import Settings
from ormah.engine.memory_engine import MemoryEngine


@pytest.fixture
def client(tmp_memory_dir):
    settings = Settings(memory_dir=tmp_memory_dir, backup_dir=tmp_memory_dir.parent / "backups")
    engine = MemoryEngine(settings)
    engine.startup()

    # Create a fresh app without the production lifespan to avoid
    # writing to the real memory directory
    test_app = FastAPI()
    test_app.include_router(agent_router)
    test_app.include_router(admin_router)
    test_app.include_router(stats_router)
    test_app.include_router(ui_router)
    test_app.state.engine = engine
    test_app.state.maintenance_manager = MaintenanceManager(engine)

    with TestClient(test_app) as c:
        yield c

    engine.shutdown()


def test_health(client):
    resp = client.get("/admin/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_remember_and_recall(client):
    # Remember
    resp = client.post("/agent/remember", json={
        "content": "Test memory content.",
        "type": "fact",
        "title": "Test memory",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["node_id"] is not None

    node_id = data["node_id"]

    # Recall by ID
    resp = client.get(f"/agent/recall/{node_id}")
    assert resp.status_code == 200
    assert "Test memory" in resp.json()["text"]


def test_recall_not_found(client):
    resp = client.get("/agent/recall/nonexistent-id")
    assert resp.status_code == 404


def test_recall_by_an_ambiguous_short_id_names_every_candidate(client):
    """Two memories share the Short id `deadbeef`. The agent holding only that Short id
    must learn the reference is ambiguous and get the Full ids to retry with, not a
    "not found" and not one of the two picked at random."""
    from ormah.models.node import MemoryNode, NodeType, Tier

    engine = client.app.state.engine
    ids = [f"deadbeef-0000-0000-0000-00000000000{s}" for s in "ab"]
    for node_id in ids:
        node = MemoryNode(
            id=node_id, type=NodeType.fact, tier=Tier.working,
            title=f"Collider {node_id[-1]}", content="colliding", source="test",
        )
        engine.builder.index_single(engine.file_store.save(node))

    resp = client.get("/agent/recall/deadbeef")

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "ambiguous" in detail.lower()
    assert all(node_id in detail for node_id in ids)


_UNIQUE_ID = "cafef00d-0000-4000-8000-000000000001"
_OTHER_ID = "0ddba11a-0000-4000-8000-000000000002"
_ABSENT_ID = "abad1dea-0000-4000-8000-000000000003"
_COLLIDERS = [f"deadbeef-0000-4000-8000-00000000000{s}" for s in "ab"]


@pytest.fixture
def seeded(client):
    from ormah.models.node import MemoryNode, NodeType, Tier

    engine = client.app.state.engine
    for node_id in [_UNIQUE_ID, _OTHER_ID, *_COLLIDERS]:
        node = MemoryNode(
            id=node_id, type=NodeType.fact, tier=Tier.working,
            title=f"Node {node_id[:4]}", content=f"content {node_id}", source="test",
        )
        engine.builder.index_single(engine.file_store.save(node))
    return client


def _audit_ids(client) -> list[str]:
    rows = client.app.state.engine.db.conn.execute("SELECT node_id FROM audit_log").fetchall()
    return [r["node_id"] for r in rows]


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("get", "/agent/recall/{ref}", None),
        ("post", "/agent/update/{ref}", {"title": "Renamed"}),
        ("post", "/agent/outdated/{ref}", {"reason": "old"}),
        ("delete", "/agent/recall/{ref}", None),
    ],
)
class TestRoutesCanonicalizeNodeReferences:
    def _call(self, client, method, path, body, ref):
        url = path.format(ref=ref)
        if method == "get":
            return client.get(url)
        if method == "delete":
            return client.delete(url)
        return client.post(url, json=body)

    def test_unique_short_id_answers_with_the_full_id(self, seeded, method, path, body):
        resp = self._call(seeded, method, path, body, _UNIQUE_ID[:8])

        assert resp.status_code == 200
        assert resp.json()["node_id"] == _UNIQUE_ID
        if method != "get":
            assert _audit_ids(seeded) == [_UNIQUE_ID]

    def test_ambiguous_short_id_is_409_and_changes_nothing(self, seeded, method, path, body):
        resp = self._call(seeded, method, path, body, "deadbeef")

        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert all(node_id in detail for node_id in _COLLIDERS)
        assert _audit_ids(seeded) == []

    def test_absent_full_id_is_404(self, seeded, method, path, body):
        resp = self._call(seeded, method, path, body, _ABSENT_ID)

        assert resp.status_code == 404
        assert _audit_ids(seeded) == []


def test_connect_route_records_full_ids_for_short_aliases(seeded):
    resp = seeded.post(
        "/agent/connect", json={"source_id": _UNIQUE_ID[:8], "target_id": _OTHER_ID[:8]},
    )

    assert resp.status_code == 200
    rows = seeded.app.state.engine.db.conn.execute(
        "SELECT source_id, target_id FROM edges"
    ).fetchall()
    assert [(r["source_id"], r["target_id"]) for r in rows] == [(_UNIQUE_ID, _OTHER_ID)]


def test_connect_route_refuses_an_ambiguous_alias_with_409(seeded):
    resp = seeded.post(
        "/agent/connect", json={"source_id": _UNIQUE_ID, "target_id": "deadbeef"},
    )

    assert resp.status_code == 409
    assert seeded.app.state.engine.db.conn.execute(
        "SELECT COUNT(*) FROM edges"
    ).fetchone()[0] == 0


def test_stats(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert "total_nodes" in body["store"]
    assert "feedback_health" in body["whisper"]

    assert client.get("/admin/stats").status_code == 404
    assert client.get("/agent/stats").status_code == 404


def test_backup_status_empty_store(client):
    resp = client.get("/admin/backup")
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is True
    assert data["latest"] is None
    assert data["has_backupable_memory"] is False
    assert data["due"] is False
    assert data["backup_dir"].endswith("backups")


def test_backup_create_returns_updated_status(client):
    resp = client.post("/admin/backup/create")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "created"
    assert data["backup"]["name"].startswith("memory_")
    assert data["backup_status"]["latest"]["name"] == data["backup"]["name"]


def test_backup_settings_updates_runtime_config(client, tmp_path, monkeypatch):
    persisted = {}

    def fake_persist(backup_dir, retention_count):
        persisted["backup_dir"] = backup_dir
        persisted["retention_count"] = retention_count

    monkeypatch.setattr("ormah.api.routes_admin._persist_backup_settings", fake_persist)

    target_dir = tmp_path / "chosen-backups"
    resp = client.post(
        "/admin/backup/settings",
        json={"backup_dir": str(target_dir), "retention_count": 4},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "updated"
    assert data["backup_status"]["backup_dir"] == str(target_dir.resolve())
    assert data["backup_status"]["retention_count"] == 4
    assert client.app.state.engine.settings.backup_dir == target_dir.resolve()
    assert client.app.state.engine.settings.backup_retention_count == 4
    assert persisted == {"backup_dir": target_dir.resolve(), "retention_count": 4}


def test_backup_settings_rejects_zero_retention(client):
    resp = client.post(
        "/admin/backup/settings",
        json={"backup_dir": "/tmp/ormah-backups", "retention_count": 0},
    )

    assert resp.status_code == 422


def test_search(client):
    # Add a memory first
    client.post("/agent/remember", json={
        "content": "SQLite is used for the graph index.",
        "type": "decision",
        "title": "SQLite choice",
    })

    resp = client.post("/agent/recall", json={"query": "sqlite graph"})
    assert resp.status_code == 200


def test_context_endpoint_removed(client):
    resp = client.get("/agent/context")
    assert resp.status_code == 404


def test_connect(client):
    r1 = client.post("/agent/remember", json={"content": "A", "type": "fact"})
    r2 = client.post("/agent/remember", json={"content": "B", "type": "fact"})

    resp = client.post("/agent/connect", json={
        "source_id": r1.json()["node_id"],
        "target_id": r2.json()["node_id"],
        "edge": "related_to",
    })
    assert resp.status_code == 200
    assert "Connected" in resp.json()["text"]


def test_maintenance_runs_in_background_and_stats_stay_available(client):
    app = client.app
    started = threading.Event()
    release = threading.Event()
    original = app.state.engine.get_maintenance_batches

    def slow_batches():
        started.set()
        release.wait(timeout=5)
        return {
            "link_candidates": [],
            "conflict_candidates": [],
            "merge_candidates": [],
            "consolidation_clusters": [],
            "summary": "nothing to process",
        }

    app.state.engine.get_maintenance_batches = slow_batches
    try:
        resp = client.post("/agent/maintenance", json={})
        assert resp.status_code == 202
        assert resp.json()["status"] == "running_phase1"
        assert started.wait(timeout=1)

        stats = client.get("/stats")
        assert stats.status_code == 200

        release.set()
        deadline = time.time() + 2
        status = None
        while time.time() < deadline:
            poll = client.get("/agent/maintenance", params={"job_id": resp.json()["job_id"]})
            status = poll.json()
            if status["status"] == "awaiting_results":
                break
            time.sleep(0.05)
        assert status is not None
        assert status["status"] == "awaiting_results"
        assert "batches" in status
    finally:
        app.state.engine.get_maintenance_batches = original
        release.set()


def test_maintenance_rejects_competing_claim(client):
    app = client.app
    release = threading.Event()
    original = app.state.engine.get_maintenance_batches

    def slow_batches():
        release.wait(timeout=5)
        return {
            "link_candidates": [],
            "conflict_candidates": [],
            "merge_candidates": [],
            "consolidation_clusters": [],
            "summary": "nothing to process",
        }

    app.state.engine.get_maintenance_batches = slow_batches
    try:
        first = client.post("/agent/maintenance", json={})
        second = client.post("/agent/maintenance", json={})

        assert first.status_code == 202
        assert second.status_code == 200
        assert second.json()["status"] == "busy"
        assert "job_id" not in second.json()
        assert "batches" not in second.json()
    finally:
        app.state.engine.get_maintenance_batches = original
        release.set()


def test_maintenance_phase2_apply_completes_via_routes(client):
    app = client.app
    original_batches = app.state.engine.get_maintenance_batches
    original_apply = app.state.engine.apply_maintenance_results

    def ready_batches():
        return {
            "link_candidates": [],
            "conflict_candidates": [],
            "merge_candidates": [],
            "consolidation_clusters": [],
            "summary": "nothing to process",
        }

    def apply_results(results, issued=None):
        assert results == {"edges": []}
        return {"edges": 1, "merges": 0, "consolidations": 0, "skipped": 0}

    app.state.engine.get_maintenance_batches = ready_batches
    app.state.engine.apply_maintenance_results = apply_results
    try:
        start = client.post("/agent/maintenance", json={})
        assert start.status_code in {200, 202}
        job_id = start.json()["job_id"]
        phase1 = start.json()
        deadline = time.time() + 2
        while phase1["status"] != "awaiting_results" and time.time() < deadline:
            poll = client.get("/agent/maintenance", params={"job_id": job_id})
            phase1 = poll.json()
            if phase1["status"] == "awaiting_results":
                break
            time.sleep(0.05)
        assert phase1 is not None
        assert phase1["status"] == "awaiting_results"

        phase2 = client.post(
            "/agent/maintenance",
            json={"job_id": job_id, "results": {"edges": []}},
        )
        assert phase2.status_code == 202
        assert phase2.json()["status"] in {"running_phase2", "completed"}

        deadline = time.time() + 2
        final = phase2.json()
        while final["status"] != "completed" and time.time() < deadline:
            poll = client.get("/agent/maintenance", params={"job_id": job_id})
            final = poll.json()
            if final["status"] == "completed":
                break
            time.sleep(0.05)
        assert final is not None
        assert final["status"] == "completed"
        assert final["apply_summary"] == {
            "edges": 1,
            "merges": 0,
            "consolidations": 0,
            "skipped": 0,
        }
    finally:
        app.state.engine.get_maintenance_batches = original_batches
        app.state.engine.apply_maintenance_results = original_apply
