"""Whisper, startup and setup against a missing, incomplete or complete reranker cache.

These go through the real cache check and FastEmbed's own ``download_model``. Only the
Hugging Face calls, the retry sleep, and the ONNX and tokenizer loads are faked.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastembed.common import model_management
from huggingface_hub.hf_api import RepoFile

from ormah.embeddings import reranker
from ormah.engine.memory_engine import MemoryEngine
from ormah.setup import _preload_local_models

REVISION = "a" * 40
TOKENIZER_FILES = {"tokenizer.json": b"tokenizer", "tokenizer_config.json": b"settings"}
REPO_FILES = {"config.json": b"{}", "onnx/model.onnx": b"weights", **TOKENIZER_FILES}
INCOMPLETE = [
    "empty directory",
    "no weights",
    "no tokenizer.json",
    "no tokenizer_config.json",
]


class FakeHub:
    """Hugging Face as FastEmbed sees it. It starts unreachable."""

    def __init__(self, cache_dir: Path):
        self.model_dir = cache_dir / "models--Xenova--ms-marco-MiniLM-L-6-v2"
        self.reachable = False
        self.online_attempts = 0
        self.sleeps: list[float] = []
        self.sessions = 0
        self._read_cache = model_management.snapshot_download

    def model_info(self, repo_id, **kwargs):
        self.online_attempts += 1
        if not self.reachable:
            raise OSError("network unavailable")
        return SimpleNamespace(sha=REVISION)

    def list_repo_tree(self, repo_id, **kwargs):
        return [
            RepoFile(path=path, size=len(data), oid=path) for path, data in REPO_FILES.items()
        ]

    def snapshot_download(self, repo_id, *, local_files_only=False, **kwargs):
        if local_files_only:
            return self._read_cache(repo_id=repo_id, local_files_only=True, **kwargs)
        return str(self.write_snapshot(REPO_FILES))

    def write_snapshot(self, files: dict[str, bytes]) -> Path:
        (self.model_dir / "refs").mkdir(parents=True, exist_ok=True)
        (self.model_dir / "refs" / "main").write_text(REVISION)
        snapshot = self.model_dir / "snapshots" / REVISION
        for path, data in files.items():
            (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / path).write_bytes(data)
        return snapshot

    def leave_cache(self, state: str) -> None:
        if state == "empty directory":
            self.model_dir.mkdir(parents=True, exist_ok=True)
        elif state == "no weights":
            self.write_snapshot({"config.json": REPO_FILES["config.json"]})
        elif state.removeprefix("no ") in TOKENIZER_FILES:
            lost = state.removeprefix("no ")
            self.write_snapshot({k: v for k, v in REPO_FILES.items() if k != lost})
        elif state != "missing":
            raise ValueError(state)

    def forget_calls(self) -> None:
        self.online_attempts = 0
        self.sleeps.clear()
        self.sessions = 0

    def load_session(self, model_path, **kwargs):
        self.sessions += 1
        if not Path(model_path).is_file():
            raise RuntimeError(f"{model_path} does not exist")
        return MagicMock()


def load_tokenizer(model_dir):
    for name in TOKENIZER_FILES:
        if not (model_dir / name).exists():
            raise ValueError(f"Could not find {name} in {model_dir}")
    return MagicMock(), {}


@pytest.fixture
def hub(monkeypatch, tmp_path_factory):
    cache_dir = tmp_path_factory.mktemp("reranker_cache")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache_dir))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(reranker, "_model_cache", {})

    hub = FakeHub(cache_dir)
    for name in ("model_info", "list_repo_tree", "snapshot_download"):
        monkeypatch.setattr(model_management, name, getattr(hub, name))
    monkeypatch.setattr(model_management, "time", SimpleNamespace(sleep=hub.sleeps.append))
    monkeypatch.setattr(
        "fastembed.rerank.cross_encoder.onnx_text_model.load_tokenizer",
        load_tokenizer,
    )
    monkeypatch.setattr("onnxruntime.InferenceSession", hub.load_session)
    return hub


@pytest.fixture
def start_engine(hub, settings):
    """Start an engine whose only model is the reranker."""
    engines = []

    def start() -> MemoryEngine:
        with (
            patch.object(MemoryEngine, "_warmup_embedder"),
            patch.object(MemoryEngine, "_ensure_self_node"),
        ):
            engine = MemoryEngine(settings)
            engines.append(engine)
            engine.startup()
        engine.settings.claude_maintenance_enabled = False
        engine.db.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('onboarding_prompted', '1')"
        )
        engine.db.conn.commit()
        return engine

    yield start
    for engine in engines:
        engine.shutdown()


def run_setup(settings) -> None:
    with (
        patch("ormah.setup.settings", settings),
        patch("ormah.embeddings.local_adapter.LocalAdapter"),
    ):
        _preload_local_models()


def whisper(engine: MemoryEngine) -> dict:
    """Send one prompt and return the scoring options that its whisper used."""
    with patch.object(
        engine.context_builder, "build_whisper_context", return_value="whisper"
    ) as build:
        assert engine.get_whisper_context("where do I live?") == "whisper"
    return build.call_args.kwargs


@pytest.mark.parametrize("reachable", [False, True], ids=["offline", "online"])
@pytest.mark.parametrize("state", INCOMPLETE)
def test_whisper_with_incomplete_cache_stays_off_the_network(hub, start_engine, state, reachable):
    engine = start_engine()
    hub.leave_cache(state)
    hub.reachable = reachable
    hub.forget_calls()

    for _ in range(2):
        used = whisper(engine)
        assert used["reranker_enabled"] is False
        assert used["injection_gate"] == engine.settings.whisper_injection_gate_no_reranker

    assert hub.online_attempts == 0
    assert hub.sleeps == []
    assert hub.sessions == 0


@pytest.mark.parametrize("reachable", [False, True], ids=["offline", "online"])
def test_whisper_stays_off_the_network_when_the_cache_vanishes_before_the_load(
    hub, start_engine, reachable
):
    engine = start_engine()
    hub.write_snapshot(REPO_FILES)
    hub.reachable = reachable
    hub.forget_calls()
    real_check = reranker.model_is_cached
    found = []

    def check_then_lose_the_cache(model_name):
        found.append(real_check(model_name))
        shutil.rmtree(hub.model_dir)
        return found[-1]

    with patch.object(reranker, "model_is_cached", check_then_lose_the_cache):
        used = whisper(engine)

    assert found == [True]
    assert used["reranker_enabled"] is False
    assert hub.online_attempts == 0
    assert hub.sleeps == []

    hub.write_snapshot(REPO_FILES)
    assert whisper(engine)["reranker_enabled"] is True
    assert hub.online_attempts == 0


def test_whisper_loads_the_reranker_that_setup_completed_after_startup(
    hub, start_engine, settings
):
    hub.leave_cache("empty directory")
    engine = start_engine()
    assert whisper(engine)["reranker_enabled"] is False

    hub.reachable = True
    run_setup(settings)
    reranker._model_cache.clear()  # setup runs in a process of its own
    hub.reachable = False
    hub.forget_calls()

    used = whisper(engine)
    assert used["reranker_enabled"] is True
    assert used["injection_gate"] == engine.settings.whisper_injection_gate
    assert settings.whisper_reranker_model in reranker._model_cache
    assert hub.online_attempts == 0


@pytest.mark.parametrize("state", ["missing", *INCOMPLETE])
def test_startup_downloads_a_missing_or_incomplete_reranker(hub, start_engine, state):
    hub.leave_cache(state)
    hub.reachable = True

    engine = start_engine()

    assert hub.online_attempts == 1
    assert whisper(engine)["reranker_enabled"] is True


@pytest.mark.parametrize("state", ["missing", *INCOMPLETE])
def test_setup_downloads_a_missing_or_incomplete_reranker(hub, settings, state):
    hub.leave_cache(state)
    hub.reachable = True

    run_setup(settings)

    assert hub.online_attempts == 1
    assert reranker.model_is_cached(settings.whisper_reranker_model)
