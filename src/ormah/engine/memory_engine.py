"""Central facade for all memory operations."""

from __future__ import annotations

import json
import hashlib
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
import logging
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ormah import lifecycle
from ormah.embeddings.runtime import inference_request
from ormah.config import Settings
from ormah.embeddings.text import embedding_text as _embedding_text
from ormah.engine.context_builder import ContextBuilder
from ormah.engine.node_reference import (
    FULL_ID_LENGTH,
    PATTERN_CHARACTERS,
    SHORT_ID_LENGTH,
    NodeResolution,
    resolve_node_reference,
)
from ormah.engine.maintenance_signal import (
    is_maintenance_due_signal,
    maintenance_due_signal,
)
from ormah.engine.tier_manager import TierManager
from ormah.engine.whisper_health import compute_whisper_health
from ormah.engine.traversal import (
    format_node_with_neighbors,
    format_search_results,
)
from ormah.index.builder import IndexBuilder
from ormah.index.db import Database
from ormah.index.graph import GraphIndex
from ormah.models.node import (
    ConnectRequest,
    Connection,
    CreateNodeRequest,
    EdgeType,
    MemoryNode,
    NodeType,
    Tier,
    UpdateNodeRequest,
)
from ormah.store.file_store import FileStore, UnresolvedNodeReference
from ormah.text.tokens import STOP_WORDS

logger = logging.getLogger(__name__)

# What a maintenance edge decision may carry: a real edge type, or "none" for a pair
# the agent looked at and chose not to link.
_MAINTENANCE_EDGE_TYPES = frozenset({"none", *(edge.value for edge in EdgeType)})

# The only types whose about_self label is trusted when the Extractor set it:
# small ones label almost everything (#61).
SELF_LABEL_TYPES = frozenset({NodeType.person, NodeType.preference})

# Edge type factors for spreading activation scoring.
# Higher factor = tighter structural link = more activation propagated.
_EMBEDDING_SCHEMA_VERSION = 2

# Issue #220: the only feedback sources that count as confirmed use. Fail-closed —
# anything not listed here, and every negative signal, does not reinforce.
# auto_heuristic is excluded pending #218 signal calibration.
_CONFIRMED_USE_SOURCES = frozenset({"explicit", "implicit", "auto_llm_judge"})

# Lifecycle-model version. 1 = the legacy FSRS seed (previously recorded as the
# boolean meta key 'fsrs_migrated'); 2 = bounded reinforcement (#221). An integer
# so a future curve migration can tell which model produced the stored values.
LIFECYCLE_MODEL_VERSION = 2


def _generate_title(content: str, max_chars: int = 60) -> str:
    """Generate a short title from the first line/sentence of content."""
    # Take the first line
    first_line = content.strip().split("\n", 1)[0].strip()
    if len(first_line) <= max_chars:
        return first_line
    # Truncate at last word boundary within max_chars
    truncated = first_line[:max_chars].rsplit(" ", 1)[0]
    return truncated + "…" if truncated else first_line[:max_chars]


# Edge type factors for spreading activation scoring.
# Higher factor = tighter structural link = more activation propagated.
_EDGE_TYPE_FACTORS: dict[str, float] = {
    "supports": 1.0,
    "part_of": 1.0,
    "depends_on": 1.0,
    "defines": 1.0,
    "derived_from": 1.0,
    "evolved_from": 0.8,
    "related_to": 0.7,
    "contradicts": 0.4,
}


def _serialized_memory_operation(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._memory_operation_lock:
            return method(self, *args, **kwargs)

    return locked


class MemoryEngine:
    """Main facade: remember(), recall(), connect(), context()."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.maintenance_is_active: Callable[[], bool] | None = None
        self._memory_operation_lock = threading.RLock()
        self.file_store = FileStore(settings.nodes_dir, self._memory_operation_lock)
        self.db = Database(settings.db_path)
        self.db.init_schema()
        self.db.init_vec_table(settings.embedding_dim)

        self.graph = GraphIndex(self.db)
        self.builder = IndexBuilder(self.db, self.file_store)
        self.tier_manager = TierManager(settings.core_memory_cap)
        self.context_builder = ContextBuilder(self.graph, engine=self)

        self.user_node_id: str | None = None

        # Lazy-loaded components
        self._hybrid_search = None
        self._hybrid_search_lock = threading.Lock()
        self._whisper_reranker_available = False

    def startup(self) -> None:
        """Initialize on server start: rebuild index if empty, ensure self node."""
        count = self.db.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        if count == 0:
            n = self.builder.full_rebuild()
            logger.info("Initial index rebuild: %d nodes", n)

        # Rebuild FTS index if tokenizer was migrated
        fts_rebuild_row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'fts_needs_rebuild'"
        ).fetchone()
        if fts_rebuild_row and fts_rebuild_row["value"] == "1":
            logger.info("Rebuilding FTS index after tokenizer migration")
            n = self.builder.full_rebuild()
            logger.info("FTS rebuild complete: %d nodes", n)
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('fts_needs_rebuild', '0')"
                )

        # Re-embed nodes if the vector store is missing entries or schema version changed
        vec_count = self.db.conn.execute("SELECT count(*) FROM node_vectors").fetchone()[0]
        stored_version_row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_schema_version'"
        ).fetchone()
        stored_version = int(stored_version_row["value"]) if stored_version_row else 0
        needs_reindex = (count > 0 and vec_count < count) or stored_version < _EMBEDDING_SCHEMA_VERSION

        if needs_reindex:
            reason = "schema version change" if stored_version < _EMBEDDING_SCHEMA_VERSION else "missing entries"
            logger.info("Re-indexing embeddings (%s): vec=%d, nodes=%d, schema v%d→v%d",
                        reason, vec_count, count, stored_version, _EMBEDDING_SCHEMA_VERSION)
            self._reindex_all_embeddings()
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_schema_version', ?)",
                    (str(_EMBEDDING_SCHEMA_VERSION),),
                )

        # One-time FSRS data migration: seed stability from access patterns
        self._migrate_fsrs()

        self._ensure_self_node()
        self._migrate_identity_tiers()
        self._seed_initial_maintenance_grace_period()
        self._warmup_embedder()
        self._warmup_reranker()

    def _migrate_fsrs(self) -> None:
        """Seed FSRS stability once, and record the store's lifecycle-model version."""
        version = self._lifecycle_model_version()
        if version >= LIFECYCLE_MODEL_VERSION:
            return

        if version == 0:
            self._seed_stability_from_access_count()

        with self.db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES "
                "('lifecycle_model_version', ?)",
                (str(LIFECYCLE_MODEL_VERSION),),
            )
            # Keep the legacy flag in sync so rolling back to a binary that only
            # knows 'fsrs_migrated' does not reseed a store built under #221.
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('fsrs_migrated', '1')"
            )

    def _lifecycle_model_version(self) -> int:
        """Read the store's lifecycle-model version, upgrading the legacy flag.

        Stores written before #221 only carry the boolean 'fsrs_migrated' key,
        which could say migrated/not-migrated and nothing else; it maps to
        version 1.

        An ambiguous signal fails closed at 1 (already migrated), because the
        only action version 0 unlocks is a destructive one: the seed overwrites
        stability and rewrites the Markdown. Skipping a needed seed leaves
        defaults in place; running an unneeded one destroys real values. Only
        the total absence of any signal — no version key, no legacy flag, and
        no node carrying last_review — returns 0.

        #223 deliberately does not bump this. The version records which
        reinforcement model wrote a store's stability values; #223 changes a
        creation default and adds a column, not the model. A bump would not
        help either way — this is a store-level flag, and a real store spans
        both eras of nodes.
        """
        row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'lifecycle_model_version'"
        ).fetchone()
        if row:
            try:
                return int(row["value"])
            except (TypeError, ValueError):
                return 1

        legacy = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'fsrs_migrated'"
        ).fetchone()
        if legacy:
            return 1

        # No meta at all. SQLite is derived and excluded from backups
        # (backup.py:331-334), so this is also what a fresh-device restore or a
        # deleted index looks like — not only a genuinely pre-FSRS store. Ask
        # the durable source instead: last_review lives in the Markdown
        # frontmatter (markdown.py:72-73) and is restored on rebuild
        # (builder.py:161), so any store that ever seeded or reinforced carries
        # it. Seeding over that would overwrite stability the user actually earned.
        reviewed = self.db.conn.execute(
            "SELECT 1 FROM nodes WHERE last_review IS NOT NULL LIMIT 1"
        ).fetchone()
        return 1 if reviewed else 0

    def _seed_stability_from_access_count(self) -> None:
        """Seed FSRS stability from access_count, updating both DB and markdown."""
        rows = self.db.conn.execute(
            "SELECT id, access_count, last_accessed FROM nodes"
        ).fetchall()

        with self.db.transaction() as conn:
            for r in rows:
                access_count = r["access_count"] or 0
                stability = min(30.0, access_count * 2.0) if access_count > 0 else 1.0
                last_review = r["last_accessed"]

                # Update DB
                conn.execute(
                    "UPDATE nodes SET stability = ?, last_review = ? WHERE id = ?",
                    (stability, last_review, r["id"]),
                )

                # Update markdown file
                node = self.file_store.load(r["id"])
                if node is not None:
                    node.stability = stability
                    if last_review:
                        try:
                            node.last_review = datetime.fromisoformat(last_review)
                        except (ValueError, TypeError):
                            pass
                    self.file_store.save(node)

        logger.info("FSRS data migration complete: seeded %d nodes from access_count", len(rows))

    def _seed_initial_maintenance_grace_period(self) -> None:
        """Avoid firing agent-backed maintenance immediately on fresh installs."""
        if not getattr(self.settings, "claude_maintenance_enabled", False):
            return

        row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'last_maintenance_run'"
        ).fetchone()
        if row is not None:
            return

        now = datetime.now(timezone.utc).isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_maintenance_run', ?)",
                (now,),
            )
        logger.info("Seeded initial maintenance grace period at %s", now)

    def _ensure_self_node(self) -> None:
        """Load or create the user self node."""
        row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'user_node_id'"
        ).fetchone()

        if row:
            node_id = row["value"]
            # Verify node still exists on disk
            if self.file_store.load(node_id) is not None:
                self.user_node_id = node_id
                return
            # Node gone from disk — fall through to create a new one

        # Create self node
        node = MemoryNode(
            type=NodeType.person,
            tier=Tier.core,
            source="system:self",
            space=None,
            tags=["self", "identity"],
            title="Self",
            content="The user's identity and personal information.",
        )

        path = self.file_store.save(node)
        self.builder.index_single(path)
        self._index_embedding(node)

        # Persist in meta table
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('user_node_id', ?)",
                (node.id,),
            )
        self.user_node_id = node.id
        logger.info("Created user self node: %s", node.id[:8])

    def _migrate_identity_tiers(self) -> None:
        """One-time migration: fix identity node tiers and edges.

        Phase 1 (identity_tier_migrated): Demote core identity preferences to working.
        Phase 2 (identity_edges_repaired): Re-link orphaned about_self nodes that lost
        their 'defines' edge (e.g. after consolidation merged the linked original).
        """
        conn = self.db.conn
        if not self.user_node_id:
            return

        # Phase 1: demote core identity preferences to working
        if not conn.execute(
            "SELECT value FROM meta WHERE key = 'identity_tier_migrated'"
        ).fetchone():
            with self.db.transaction() as conn:
                identity_ids = [
                    r["target_id"]
                    for r in conn.execute(
                        "SELECT target_id FROM edges WHERE source_id = ? AND edge_type = 'defines'",
                        (self.user_node_id,),
                    ).fetchall()
                ]
                if identity_ids:
                    placeholders = ",".join("?" * len(identity_ids))
                    demoted = conn.execute(
                        f"UPDATE nodes SET tier = 'working' WHERE id IN ({placeholders}) "
                        f"AND tier = 'core' AND type NOT IN ('person')",
                        identity_ids,
                    ).rowcount
                    if demoted:
                        for nid in identity_ids:
                            node = self.file_store.load(nid)
                            if node and node.tier == Tier.core and node.type != NodeType.person:
                                node.tier = Tier.working
                                # Tier change is a content mutation; the one-time
                                # completion flag means it never reruns, so an
                                # unstamped save could lose permanently to a stale
                                # remote copy under LWW sync.
                                node.touch_updated()
                                self.file_store.save(node)
                        logger.info("Migrated %d identity nodes from core to working tier", demoted)

                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('identity_tier_migrated', '1')"
                )

        # Phase 2: re-link orphaned about_self nodes missing their defines edge
        if not self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'identity_edges_repaired'"
        ).fetchone():
            with self.db.transaction() as conn:
                # Find non-archival nodes with about_self tag but no defines edge
                orphaned = conn.execute(
                    """
                    SELECT n.id FROM nodes n
                    JOIN node_tags t ON n.id = t.node_id AND t.tag = 'about_self'
                    WHERE n.tier != 'archival'
                      AND n.id != ?
                      AND n.id NOT IN (
                          SELECT target_id FROM edges
                          WHERE source_id = ? AND edge_type = 'defines'
                      )
                    """,
                    (self.user_node_id, self.user_node_id),
                ).fetchall()

                now = datetime.now(timezone.utc).isoformat()
                linked = 0
                for row in orphaned:
                    conn.execute(
                        "INSERT OR IGNORE INTO edges (source_id, target_id, edge_type, weight, created) "
                        "VALUES (?, ?, 'defines', 1.0, ?)",
                        (self.user_node_id, row["id"], now),
                    )
                    linked += 1

                # Persist repaired edges to the self node's markdown too — the
                # edges table is derived and wiped on full_rebuild, and the
                # completion flag means this repair never reruns.
                if linked:
                    self_node = self.file_store.load(self.user_node_id)
                    if self_node:
                        existing_targets = {c.target for c in self_node.connections}
                        added_md = 0
                        for row in orphaned:
                            if row["id"] not in existing_targets:
                                self_node.connections.append(
                                    Connection(
                                        target=row["id"],
                                        edge=EdgeType.defines,
                                        weight=1.0,
                                    )
                                )
                                added_md += 1
                        if added_md:
                            self_node.touch_updated()
                            self.file_store.save(self_node)

                # Also demote any remaining core preferences (missed by phase 1
                # because they had no defines edge at that time)
                demoted = conn.execute(
                    """
                    UPDATE nodes SET tier = 'working'
                    WHERE id IN (
                        SELECT n.id FROM nodes n
                        JOIN node_tags t ON n.id = t.node_id AND t.tag = 'about_self'
                        WHERE n.tier = 'core' AND n.type NOT IN ('person')
                        AND n.id != ?
                    )
                    """,
                    (self.user_node_id,),
                ).rowcount
                if demoted:
                    # Update file store copies
                    for row in conn.execute(
                        """
                        SELECT n.id FROM nodes n
                        JOIN node_tags t ON n.id = t.node_id AND t.tag = 'about_self'
                        WHERE n.tier = 'working' AND n.type NOT IN ('person')
                        AND n.id != ?
                        """,
                        (self.user_node_id,),
                    ).fetchall():
                        node = self.file_store.load(row["id"])
                        if node and node.tier == Tier.core:
                            node.tier = Tier.working
                            node.touch_updated()
                            self.file_store.save(node)

                if linked:
                    logger.info("Re-linked %d orphaned identity nodes", linked)
                if demoted:
                    logger.info("Demoted %d remaining core preferences to working", demoted)

                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('identity_edges_repaired', '1')"
                )

    def _warmup_embedder(self) -> None:
        """Load the embedding model now so the first request doesn't stall.

        On a fresh install the local model may need to be downloaded (~420 MB).
        Running this during startup ensures the health endpoint only becomes
        reachable after the model is ready.
        """
        try:
            from ormah.embeddings.encoder import get_encoder

            get_encoder(self.settings).encode("")
        except Exception as e:
            logger.warning("Embedding model warmup failed: %s", e)

    def _warmup_reranker(self) -> None:
        """Download/load the whisper reranker before the server becomes ready.

        Model provisioning must not depend on first-run agent onboarding: desktop upgrades can
        legitimately reuse an existing onboarding marker on a machine whose model cache is empty.
        A download failure still degrades to conservative embedding-only whisper so local memory
        remains usable offline.
        """
        if not self.settings.whisper_reranker_enabled:
            logger.info("Whisper reranker disabled in settings.")
            self._whisper_reranker_available = False
            return

        try:
            from ormah.embeddings.cache import get_fastembed_cache_dir
            from ormah.embeddings.reranker import model_is_cached, preload_model

            model_name = self.settings.whisper_reranker_model
            cache_dir = get_fastembed_cache_dir()
            logger.info(
                "Whisper reranker check: model=%s cache_dir=%s",
                model_name,
                cache_dir,
            )
            if not model_is_cached(model_name):
                logger.info(
                    "Whisper reranker model %s is not cached in %s; downloading...",
                    model_name,
                    cache_dir,
                )

            logger.info("Loading whisper reranker...")
            preload_model(model_name)
            self._whisper_reranker_available = True
            logger.info("Whisper reranker ready.")
        except Exception as e:
            logger.warning(
                "Whisper reranker unavailable; whisper will run without reranking: %s",
                e,
            )
            self._whisper_reranker_available = False

    def _refresh_whisper_reranker_if_cached(self) -> bool:
        """Load the whisper reranker if setup cached it after server startup.

        The desktop app starts the server before the user clicks "Connect".
        That setup path can download the reranker after startup, so a one-time
        startup check is not enough. This method never downloads: it only
        notices an already-cached model and loads it into the process cache.
        """
        if not self.settings.whisper_reranker_enabled:
            return False
        if self._whisper_reranker_available:
            return True

        try:
            from ormah.embeddings.reranker import model_is_cached, preload_model

            model_name = self.settings.whisper_reranker_model
            if not model_is_cached(model_name):
                return False

            logger.info("Whisper reranker found on disk after startup; loading...")
            preload_model(model_name)
            self._whisper_reranker_available = True
            logger.info("Whisper reranker ready.")
            return True
        except Exception as e:
            logger.warning("Whisper reranker refresh failed: %s", e)
            return False

    def shutdown(self) -> None:
        self.db.close()

    # --- Core operations ---

    def resolve_node_reference(self, reference: str) -> NodeResolution:
        """Resolve a caller's node reference (Full id or Short id alias) to one Full id.

        Every entry point that writes or reinforces calls this before any side effect,
        and acts only on `full_id`. See `ormah.engine.node_reference` for the rules.
        """
        return resolve_node_reference(self.graph, self.file_store, reference)

    def _load_referenced_node(self, reference: str, action: str) -> MemoryNode | None:
        """Resolve *reference* and load that memory's file, for an entry point that writes.

        Returns None only for a confirmed absence. Raises `UnresolvedNodeReference`
        when Ormah cannot tell which memory the reference names, or cannot read the
        file of the one it names: a refusal is an exception, never a return value a
        caller could take for success.
        """
        resolution = self.resolve_node_reference(reference)
        if resolution.problem is not None:
            raise UnresolvedNodeReference(
                f"Cannot {action} {reference}: {resolution.problem} Nothing was changed."
            )
        if resolution.full_id is None:
            return None
        try:
            return self.file_store.resolve(resolution.full_id)
        except UnresolvedNodeReference as exc:
            raise UnresolvedNodeReference(
                f"Cannot {action} {reference}: {exc} Nothing was changed."
            ) from exc

    def _canonical_connections(
        self, connections: list[Connection]
    ) -> tuple[list[Connection], list[str]]:
        """Resolve each connection target to a Full id; drop and describe the rest.

        A link is an annotation on a memory, not the memory itself, so an alias that
        does not name exactly one memory is skipped rather than failing the write it
        rides on. The caller reports each skip back to the agent.
        """
        kept: list[Connection] = []
        skipped: list[str] = []
        seen: set[tuple[str, EdgeType]] = set()
        for connection in connections:
            resolution = self.resolve_node_reference(connection.target)
            if resolution.full_id is None:
                skipped.append(
                    resolution.problem
                    or f"No memory has the id {connection.target}."
                )
                continue
            # A Short id and the Full id of one memory are the same link.
            if (resolution.full_id, connection.edge) in seen:
                continue
            seen.add((resolution.full_id, connection.edge))
            kept.append(connection.model_copy(update={"target": resolution.full_id}))
        return kept, skipped

    @staticmethod
    def _skipped_links_note(skipped: list[str]) -> str:
        if not skipped:
            return ""
        lines = [f"\nSkipped {len(skipped)} link(s) that did not name exactly one memory:"]
        lines.extend(f"  - {reason}" for reason in skipped)
        return "\n".join(lines)

    @contextmanager
    def memory_operation(self):
        """Exclude a live graph mutation while a full restore is swapping files."""

        with self._memory_operation_lock:
            yield

    @_serialized_memory_operation
    def remember(self, req: CreateNodeRequest, agent_id: str | None = None) -> tuple[str, str]:
        """Store a new memory. Returns (node_id, formatted_text)."""
        title = req.title
        if not title and req.content.strip():
            title = _generate_title(req.content)

        # Links arrive as whatever the agent holds, often a Short id from a whisper.
        # Stored raw, a Short id never became an edge (the index matches Full ids)
        # and stayed in the markdown as a dangling alias.
        connections, skipped_links = self._canonical_connections(req.connections)

        node = MemoryNode(
            type=req.type,
            tier=req.tier,
            source=req.source or f"agent:{agent_id or 'unknown'}",
            space=req.space,
            tags=req.tags,
            connections=connections,
            title=title,
            content=req.content,
            confidence=req.confidence,
            stability=self.settings.fsrs_initial_stability,
        )

        # Mark and promote identity nodes
        if req.about_self:
            if "about_self" not in node.tags:
                node.tags.append("about_self")
            if node.type == NodeType.person:
                node.tier = Tier.core

        # Enforce core cap
        if node.tier == Tier.core:
            protected = {self.user_node_id} if self.user_node_id else set()
            core_nodes = [
                self.file_store.load(r["id"])
                for r in self.graph.get_nodes_by_tier("core")
            ]
            core_nodes = [n for n in core_nodes if n is not None]
            core_nodes.append(node)
            demoted = self.tier_manager.enforce_core_cap(core_nodes, protected_ids=protected)
            for d in demoted:
                self.file_store.save(d)

        path = self.file_store.save(node)
        self.builder.index_single(path)

        # Index embedding and auto-link to similar nodes
        self._index_embedding(node)
        auto_links = self._auto_link_node(node)

        # Link to self node if about_self
        if req.about_self and self.user_node_id:
            self._link_to_self(node)

        formatted = f"Remembered [{node.type.value}]: {node.title or node.content[:80]}\nID: {node.id}"
        if auto_links:
            formatted += f"\nAuto-linked to {len(auto_links)} related memories:"
            for link_id, link_title, sim in auto_links:
                formatted += f"\n  → {link_title} ({sim:.0%} similar)"
        formatted += self._skipped_links_note(skipped_links)
        return node.id, formatted

    def _encode_feedback_prompt_vec(self, prompt_text: str) -> bytes:
        """Best-effort prompt vector for feedback affinity matching."""
        try:
            search = self._get_hybrid_search()
            if search is None:
                return b""
            prompt_vec = search.encoder.encode(prompt_text)
            return prompt_vec.astype("float32").tobytes()
        except Exception as e:
            logger.warning("Failed to encode feedback prompt %r: %s", prompt_text[:80], e)
            return b""

    def _log_feedback_candidates(
        self,
        prompt_text: str,
        node_scores: list[tuple[str, float]],
        *,
        session_id: str | None = None,
        space: str | None = None,
        surface: str,
    ) -> dict[str, int]:
        """Log surfaced memories so submit_feedback can learn from them later."""
        if not node_scores:
            return {}

        unique_scores: dict[str, float] = {}
        for candidate_node_id, score in node_scores:
            if candidate_node_id and candidate_node_id not in unique_scores:
                unique_scores[candidate_node_id] = float(score)
        if not unique_scores:
            return {}

        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()
        prompt_vec_blob = self._encode_feedback_prompt_vec(prompt_text)
        now_iso = datetime.now(timezone.utc).isoformat()
        inserted: dict[str, int] = {}
        try:
            with self.db.transaction() as conn:
                retrieval_event_id = self.db.insert_retrieval_event(
                    conn,
                    surface=surface,
                    session_id=session_id or "",
                    space=space,
                    prompt_hash=prompt_hash,
                    prompt_text=prompt_text,
                    prompt_vec=prompt_vec_blob,
                    logged_at=now_iso,
                )
                for candidate_node_id, score in unique_scores.items():
                    cursor = conn.execute(
                        """
                        INSERT INTO whisper_log
                            (
                                session_id, space, prompt_hash, prompt_text, prompt_vec,
                                node_id, score, was_injected, logged_at, retrieval_event_id
                            )
                        VALUES (?, ?, ?, NULL, X'', ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id or "",
                            space,
                            prompt_hash,
                            candidate_node_id,
                            score,
                            1,
                            now_iso,
                            retrieval_event_id,
                        ),
                    )
                    inserted[candidate_node_id] = int(cursor.lastrowid)
        except Exception as e:
            logger.warning("feedback candidate logging failed: %s", e)
            return {}
        return inserted

    def _attach_feedback_log_ids(
        self, results: list[dict[str, Any]], whisper_log_ids: dict[str, int],
    ) -> list[dict[str, Any]]:
        if not whisper_log_ids:
            return results
        annotated = []
        for result in results:
            node_id = result.get("node", {}).get("id")
            if node_id in whisper_log_ids:
                result = {**result, "_whisper_log_id": whisper_log_ids[node_id]}
            annotated.append(result)
        return annotated

    @inference_request("recall")
    def recall_node(self, node_id: str, session_id: str | None = None) -> str | None:
        """Get a specific node with its neighbors, formatted as text.

        Raises `UnresolvedNodeReference` when `node_id` does not name exactly one
        memory (see `resolve_node_reference`); for an ambiguous Short id its message
        lists the Full ids. Nothing is logged or reinforced in that case.
        """
        resolution = self.resolve_node_reference(node_id)
        if resolution.problem is not None:
            raise UnresolvedNodeReference(resolution.problem)
        if resolution.full_id is None:
            return None
        node = self.graph.get_node(resolution.full_id)
        if node is None:
            return None

        resolved_node_id = node["id"]

        edges = self.graph.get_edges_for(resolved_node_id)
        neighbors = self.graph.get_neighbors(resolved_node_id, depth=1)
        whisper_log_ids = self._log_feedback_candidates(
            f"recall_node:{resolved_node_id}",
            [(resolved_node_id, 1.0)] + [
                (neighbor["id"], 0.5) for neighbor in neighbors if neighbor.get("id")
            ],
            session_id=session_id,
            space=node.get("space"),
            surface="recall_node",
        )

        # Record confirmed use: this is a deliberate single-node fetch.
        #
        # Issue #220: claim this node's own event first. _log_feedback_candidates
        # above created a whisper_log row for it and the formatter hands that id to
        # the agent, whose instructions say to submit_feedback(+1) with it when the
        # memory is drawn on. Without the claim, that feedback finds the event
        # unclaimed and reinforces a second time — one fetch counting twice, on the
        # most deliberate surface there is. Claiming here makes the later feedback a
        # no-op and leaves this reinforcement untouched.
        #
        # The claim result gates the mutator, and is not merely taken. The row above
        # is committed by _log_feedback_candidates before this transaction opens, so
        # in that window a concurrent submit_feedback using the no-whisper_log_id
        # fallback resolves the same newest row and can claim it first. Reinforcing
        # regardless would make one fetch count twice — the exact invariant the claim
        # exists to hold. A lost claim means the winner already reinforced.
        #
        # No claim, no reinforcement: reinforcement fires on the claim, never on the
        # request. When _log_feedback_candidates fails it returns {}, leaving no event
        # to latch on, and an unlatched reinforcement here would be the request-driven
        # path this issue removes.
        #
        # The mutator stays outside the transaction: it does file I/O, and with
        # @_serialized_memory_operation calling it inside would take db_lock before
        # memory_lock, inverting the order every serialized writer uses.
        target_log_id = whisper_log_ids.get(resolved_node_id)
        claimed = False
        if target_log_id is not None:
            with self.db.transaction() as conn:
                claimed = self._claim_confirmed_use(
                    conn,
                    target_log_id,
                    resolved_node_id,
                    signal=1,
                    source="explicit",
                )
        if claimed:
            # Isolated, and never propagated — the same contract submit_feedback and the
            # session watcher already implement. The claim is committed and the fetch has
            # already succeeded, so raising here would cost the agent its answer over a
            # lifecycle write. At-most-once means the claim stays taken and this
            # reinforcement is simply a logged miss; a retry would only log a second event.
            try:
                self._record_confirmed_use(resolved_node_id)
            except Exception:
                logger.exception(
                    "confirmed-use reinforcement failed for node %s", resolved_node_id
                )
        node_for_format = dict(node)
        if resolved_node_id in whisper_log_ids:
            node_for_format["_whisper_log_id"] = whisper_log_ids[resolved_node_id]
        neighbors_for_format = []
        for neighbor in neighbors:
            formatted_neighbor = dict(neighbor)
            neighbor_id = formatted_neighbor.get("id")
            if neighbor_id in whisper_log_ids:
                formatted_neighbor["_whisper_log_id"] = whisper_log_ids[neighbor_id]
            neighbors_for_format.append(formatted_neighbor)
        return format_node_with_neighbors(node_for_format, edges, neighbors_for_format)

    # Additional command-like words for detecting "pure temporal" queries.
    _STOP_WORDS = STOP_WORDS | frozenset({
        "after", "again", "above", "below", "between", "during", "further",
        "get", "give", "here", "me", "once", "only", "out", "over", "own", "same",
        "show", "tell", "then", "through", "under", "until", "up", "us",
        "while", "work", "worked", "working",
    })

    @inference_request("recall")
    def recall_search_structured(
        self, query: str, limit: int = 10, default_space: str | None = None,
        *, min_relevance: float | None = None,
        auto_temporal: bool = True, spread_activation: bool = True,
        query_vec: Any | None = None, **filters,
    ) -> list[dict]:
        """Deliberate structured recall, including direct engine and UI callers."""
        return self._search_structured(
            query, limit, default_space, min_relevance=min_relevance,
            auto_temporal=auto_temporal, spread_activation=spread_activation,
            query_vec=query_vec, **filters,
        )

    def _search_structured(
        self, query: str, limit: int = 10, default_space: str | None = None,
        *, min_relevance: float | None = None,
        auto_temporal: bool = True, spread_activation: bool = True,
        query_vec: Any | None = None, **filters,
    ) -> list[dict]:
        """Search memories and return structured results (list of dicts).

        Same logic as recall_search but returns raw dicts instead of formatted text.
        Shared retrieval for whisper and deliberate recall; inherits request origin.

        *min_relevance* overrides the deliberate-recall floor
        (settings.recall_min_relevance_score). Whisper passes 0.0: it needs
        the raw candidate pool because it applies its own floors and an
        absolute-signal gate downstream.
        """
        # Auto-extract temporal filters from query when none provided. Typed
        # applicability searches disable this: a standing rule remains relevant
        # even when the action mentions yesterday or last week.
        if (
            auto_temporal
            and not filters.get("created_after")
            and not filters.get("created_before")
        ):
            from ormah.engine.prompt_classifier import parser_for

            parser = parser_for(self.settings.temporal_locale_codes)
            if parser.has_temporal_phrases(query):
                time_params = parser.extract_time_params(query)
                filters.update(time_params)
                stripped_query = parser.strip_temporal_phrases(query)
                if stripped_query != query:
                    # A supplied vector belongs to the caller's original
                    # query. Once temporal preprocessing changes that query,
                    # HybridSearch must encode the effective text itself.
                    query_vec = None
                query = stripped_query

        explicit_spaces = filters.get("spaces")

        search = self._get_hybrid_search()
        if search is not None:
            # Fetch a wider pool so the space penalty decides what SURVIVES,
            # not just the order of whatever fit in `limit` — a current-space
            # match at raw rank 11 can now outlive a penalized cross-space hit.
            results = search.search(
                query,
                limit=limit * 3,
                query_vec=query_vec,
                **filters,
            )
            if default_space and not explicit_spaces:
                results = self._apply_space_scores(results, default_space)

            # Relevance floor: return fewer results rather than padding to
            # `limit` with cross-space noise. Recency-vouched supplements
            # (source="temporal") are exempt — their base score is not
            # semantic by design. Graph-activated neighbours
            # (source="activated"/"conflict") also bypass this floor: they are
            # added by _spread_activation *after* the cut below, so a
            # graph-vouched node may sit below the relevance floor by design.
            floor = (
                min_relevance if min_relevance is not None
                else self.settings.recall_min_relevance_score
            )
            results = [
                r for r in results
                if r.get("score", 0) >= floor or r.get("source") == "temporal"
            ]
            results = results[:limit]

            # Detect pure temporal queries (no topical signal after stripping)
            query_words = {w.lower() for w in re.findall(r'\w+', query)} - self._STOP_WORDS
            is_pure_temporal = len(query_words) == 0

            # Temporal supplement: for pure temporal queries, discard semantic
            # results entirely and use SQL recency.  For topical temporal queries,
            # supplement if under limit (existing behavior).
            created_after = filters.get("created_after")
            created_before = filters.get("created_before")
            if created_after:
                if is_pure_temporal or len(results) < limit:
                    results = self._supplement_temporal(
                        results if not is_pure_temporal else [],
                        limit, created_after, created_before, filters,
                        default_space=default_space,
                    )

            if spread_activation:
                results = self._spread_activation(results, limit)
            return results

        # Fallback to FTS only
        # Wider pool so space scores decide survival (no relevance floor
        # here: raw FTS scores are negated BM25, not on a [0,1] scale).
        fts_results = self.graph.fts_search(query, limit=limit * 3)
        created_after = filters.get("created_after")
        created_before = filters.get("created_before")
        enriched = []
        for r in fts_results:
            node = self.graph.get_node(r["id"])
            if node:
                if created_after and (node.get("created") or "") < created_after:
                    continue
                if created_before and (node.get("created") or "") > created_before:
                    continue
                enriched.append({"node": node, "score": r["score"], "source": "fts"})

        if default_space and not explicit_spaces:
            enriched = self._apply_space_scores(enriched, default_space)

        enriched = enriched[:limit]

        # Temporal fallback for FTS-only path
        if created_after and len(enriched) < limit:
            enriched = self._supplement_temporal(
                enriched, limit, created_after, created_before, filters,
                default_space=default_space,
            )

        if spread_activation:
            enriched = self._spread_activation(enriched, limit)

        return enriched

    def has_searchable_preferences(self) -> bool:
        """Return whether the applicability channel has any eligible nodes."""
        row = self.db.conn.execute(
            """
            SELECT 1
            FROM nodes
            WHERE type = 'preference'
              AND tier IN ('core', 'working')
              AND (
                  valid_until IS NULL
                  OR valid_until > strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')
              )
            LIMIT 1
            """
        ).fetchone()
        return row is not None

    @inference_request("recall")
    def recall_search(
        self,
        query: str,
        limit: int = 10,
        default_space: str | None = None,
        session_id: str | None = None,
        **filters,
    ) -> str:
        """Search memories and return formatted results.

        If default_space is set and no explicit spaces filter is provided,
        results are score-adjusted: current-project results keep their score,
        global results are scaled by space_boost_global, and other-project
        results by space_boost_other.
        """
        query_for_log = query
        # Auto-extract temporal filters from query when none provided
        if not filters.get("created_after") and not filters.get("created_before"):
            from ormah.engine.prompt_classifier import parser_for

            parser = parser_for(self.settings.temporal_locale_codes)
            if parser.has_temporal_phrases(query):
                time_params = parser.extract_time_params(query)
                filters.update(time_params)
                query = parser.strip_temporal_phrases(query)

        explicit_spaces = filters.get("spaces")

        search = self._get_hybrid_search()
        if search is not None:
            # Wider pool + space scores + relevance floor, then cut — see
            # recall_search_structured for rationale.
            results = search.search(query, limit=limit * 3, **filters)
            if default_space and not explicit_spaces:
                results = self._apply_space_scores(results, default_space)

            floor = self.settings.recall_min_relevance_score
            results = [
                r for r in results
                if r.get("score", 0) >= floor or r.get("source") == "temporal"
            ]
            results = results[:limit]

            # Detect pure temporal queries
            query_words = {w.lower() for w in re.findall(r'\w+', query)} - self._STOP_WORDS
            is_pure_temporal = len(query_words) == 0

            created_after = filters.get("created_after")
            created_before = filters.get("created_before")
            if created_after:
                if is_pure_temporal or len(results) < limit:
                    results = self._supplement_temporal(
                        results if not is_pure_temporal else [],
                        limit, created_after, created_before, filters,
                        default_space=default_space,
                    )

            results = self._spread_activation(results, limit)
            whisper_log_ids = self._log_feedback_candidates(
                query_for_log,
                [
                    (r["node"]["id"], r.get("score", 0.0))
                    for r in results
                    if r.get("node", {}).get("id")
                ],
                session_id=session_id,
                space=default_space,
                surface="recall_search",
            )
            results = self._attach_feedback_log_ids(results, whisper_log_ids)
            return format_search_results(results)

        # Fallback to FTS only
        # Wider pool so space scores decide survival (no relevance floor
        # here: raw FTS scores are negated BM25, not on a [0,1] scale).
        fts_results = self.graph.fts_search(query, limit=limit * 3)
        created_after = filters.get("created_after")
        created_before = filters.get("created_before")
        enriched = []
        for r in fts_results:
            node = self.graph.get_node(r["id"])
            if node:
                if created_after and (node.get("created") or "") < created_after:
                    continue
                if created_before and (node.get("created") or "") > created_before:
                    continue
                enriched.append({"node": node, "score": r["score"], "source": "fts"})

        if default_space and not explicit_spaces:
            enriched = self._apply_space_scores(enriched, default_space)

        enriched = enriched[:limit]

        # Temporal fallback for FTS-only path
        if created_after and len(enriched) < limit:
            enriched = self._supplement_temporal(
                enriched, limit, created_after, created_before, filters,
                default_space=default_space,
            )

        enriched = self._spread_activation(enriched, limit)
        whisper_log_ids = self._log_feedback_candidates(
            query_for_log,
            [
                (r["node"]["id"], r.get("score", 0.0))
                for r in enriched
                if r.get("node", {}).get("id")
            ],
            session_id=session_id,
            space=default_space,
            surface="recall_search",
        )

        enriched = self._attach_feedback_log_ids(enriched, whisper_log_ids)
        return format_search_results(enriched)

    @_serialized_memory_operation
    def update_node(self, node_id: str, req: UpdateNodeRequest) -> str | None:
        """Update a memory node. Returns formatted confirmation or None.

        None means confirmed absence. Raises `UnresolvedNodeReference`, having changed
        nothing, when `node_id` does not name exactly one memory.
        """
        node = self._load_referenced_node(node_id, "update")
        if node is None:
            return None
        node_id = node.id

        skipped_links: list[str] = []
        add_connections = req.add_connections
        if add_connections:
            add_connections, skipped_links = self._canonical_connections(add_connections)
            existing = {(c.target, c.edge) for c in node.connections}
            if any(c.target == node_id for c in add_connections):
                skipped_links.append(f"{node_id} is this memory itself.")
            add_connections = [
                c for c in add_connections
                if c.target != node_id and (c.target, c.edge) not in existing
            ]

        # Snapshot old state and track changed fields for audit
        old_snapshot = node.model_dump(mode="json")
        changed_fields = []
        for field in ("content", "type", "tier", "space", "tags", "title", "confidence", "valid_until"):
            if getattr(req, field, None) is not None:
                changed_fields.append(field)

        if req.content is not None:
            node.content = req.content
        if req.type is not None:
            node.type = req.type
        if req.tier is not None:
            node.tier = req.tier
        if req.space is not None:
            node.space = req.space
        if req.tags is not None:
            node.tags = req.tags
        if req.title is not None:
            node.title = req.title
        if req.confidence is not None:
            node.confidence = req.confidence
        if req.valid_until is not None:
            node.valid_until = req.valid_until
        if add_connections:
            node.connections.extend(add_connections)
            changed_fields.append("connections")
        skipped_note = self._skipped_links_note(skipped_links)

        # No-op guard: a request that changed nothing must not advance
        # `updated`, or it could beat a real remote edit under LWW sync.
        if node.model_dump(mode="json") == old_snapshot:
            return (
                f"Updated [{node.type.value}]: {node.title or node.content[:80]}\n"
                f"ID: {node.id}{skipped_note}"
            )

        node.touch_updated()
        path = self.file_store.save(node)
        self.builder.index_single(path)
        self._index_embedding(node)

        # Invalidate auto-linker checked pairs if content/title changed
        if req.content is not None or req.title is not None:
            with self.db.transaction() as conn:
                conn.execute(
                    "DELETE FROM auto_link_checked WHERE node_a = ? OR node_b = ?",
                    (node_id, node_id),
                )

        # Audit log
        self._write_audit_log(
            operation="update",
            node_id=node_id,
            node_snapshot=json.dumps(old_snapshot),
            detail=json.dumps({"changed_fields": changed_fields}),
        )

        return (
            f"Updated [{node.type.value}]: {node.title or node.content[:80]}\n"
            f"ID: {node.id}{skipped_note}"
        )

    @_serialized_memory_operation
    def delete_node(self, node_id: str) -> str | None:
        """Delete a memory node from disk and index. Returns confirmation or None.

        None means confirmed absence. Raises `UnresolvedNodeReference`, having deleted
        nothing, when `node_id` does not name exactly one memory or its file will not
        parse.
        """
        resolution = self.resolve_node_reference(node_id)
        if resolution.problem is not None:
            raise UnresolvedNodeReference(
                f"Cannot delete {node_id}: {resolution.problem} Nothing was deleted."
            )
        if resolution.full_id is None:
            return None
        reference, node_id = node_id, resolution.full_id

        # Load full node from disk for audit snapshot. Only a confirmed absence may
        # fall back to the index: an unparseable file is not one, and the index
        # lookup would remove a row the store could not vouch for.
        try:
            full_node = self.file_store.resolve(node_id)
        except UnresolvedNodeReference as exc:
            raise UnresolvedNodeReference(
                f"Cannot delete {reference}: {exc} Nothing was deleted."
            ) from exc
        if full_node is None:
            # Fall back to graph index to check existence. Exact Full id only: the
            # store has just confirmed that no file holds it.
            node = self.graph.get_node(node_id)
            if node is None or node["id"] != node_id:
                return None
            title = node.get("title") or node.get("content", "")[:60]
            snapshot = json.dumps(node)
            node_type = node.get("type", "unknown")
            node_id = node["id"]
        else:
            title = full_node.title or full_node.content[:60]
            snapshot = json.dumps(full_node.model_dump(mode="json"))
            node_type = full_node.type.value
            node_id = full_node.id  # the caller may have passed a Short id

        # After resolution, so a Short id cannot slip past it.
        if node_id == self.user_node_id:
            return "Cannot delete the user self node."

        # Audit log before deletion
        self._write_audit_log(
            operation="delete",
            node_id=node_id,
            node_snapshot=snapshot,
        )

        # Remove from index and clean up auto-linker checked pairs
        with self.db.transaction() as conn:
            self.builder._remove_node(node_id)
            conn.execute(
                "DELETE FROM auto_link_checked WHERE node_a = ? OR node_b = ?",
                (node_id, node_id),
            )

        # Soft-delete from disk (move to deleted/ directory)
        self.file_store.soft_delete(node_id)

        return f"Deleted [{node_type}]: {title}\nID: {node_id}"

    @_serialized_memory_operation
    def connect(self, req: ConnectRequest) -> str:
        """Create an edge between two nodes.

        Both ends are resolved to Full ids before anything is written; the edge row and
        the source's markdown connection name those, never the caller's alias. An end
        that does not name exactly one memory raises `UnresolvedNodeReference`, having
        written nothing; an absent end returns "<Source|Target> node X not found.", and
        two references to the same memory are refused the same way.
        """
        resolved: list[str] = []
        for label, reference in (("Source", req.source_id), ("Target", req.target_id)):
            resolution = self.resolve_node_reference(reference)
            if resolution.problem is not None:
                raise UnresolvedNodeReference(
                    f"Cannot connect: {label.lower()} {resolution.problem} "
                    "Nothing was connected."
                )
            # The edge row needs both ends in the index (foreign keys), so a file that
            # is not indexed yet is as good as absent here.
            if resolution.full_id is None or self.graph.get_node(resolution.full_id) is None:
                return f"{label} node {reference} not found."
            resolved.append(resolution.full_id)
        source_id, target_id = resolved
        if source_id == target_id:
            # Two references to one memory, typically its Short id and its Full id.
            return f"Cannot connect {source_id} to itself. Nothing was connected."

        # The source's file is read before the edge row is written. Read afterwards, a
        # file that will not parse left the row in the index with no markdown behind it.
        try:
            source_node = self.file_store.resolve(source_id)
        except UnresolvedNodeReference as exc:
            raise UnresolvedNodeReference(
                f"Cannot connect: source {exc} Nothing was connected."
            ) from exc

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO edges (source_id, target_id, edge_type, weight, created)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    target_id,
                    req.edge.value,
                    req.weight,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        # Also update the source node's markdown file. The edge row is keyed by both
        # ends and the type, so repeating a connection replaces it; the markdown keeps
        # one entry to match.
        if source_node:
            source_node.connections = [
                c for c in source_node.connections
                if (c.target, c.edge) != (target_id, req.edge)
            ]
            source_node.connections.append(
                Connection(target=target_id, edge=req.edge, weight=req.weight)
            )
            source_node.touch_updated()
            self.file_store.save(source_node)

        return f"Connected {source_id} →[{req.edge.value}]→ {target_id}"

    @inference_request("general")
    def get_whisper_context(
        self,
        prompt: str,
        space: str | None = None,
        recent_prompts: list[str] | None = None,
        session_id: str | None = None,
        _return_debug: bool = False,
    ) -> str | tuple[str, list[str]]:
        """Get compact whisper context for involuntary recall injection."""
        onboarding = self._maybe_get_onboarding_nudge(space=space)

        # Reranker unavailable (model still downloading on a fresh install,
        # or load failed): degrade to embedding-only whisper with a raised
        # (cosine-scale) gate instead of going dark. The raised gate keeps
        # degraded mode more conservative, never noisier.
        if self.settings.whisper_reranker_enabled and not self._whisper_reranker_available:
            self._refresh_whisper_reranker_if_cached()
        reranker_active = (
            self.settings.whisper_reranker_enabled and self._whisper_reranker_available
        )
        if self.settings.whisper_reranker_enabled and not reranker_active:
            logger.warning(
                "Whisper reranker unavailable (model not yet loaded?); degrading to "
                "embedding-only whisper with raised gate. prompt=%r session_id=%r",
                prompt[:80],
                session_id,
            )

        result = self.context_builder.build_whisper_context(
            prompt=prompt,
            space=space,
            user_node_id=self.user_node_id,
            max_nodes=self.settings.whisper_max_nodes,
            min_score=self.settings.whisper_min_relevance_score,
            candidate_pool_multiplier=self.settings.whisper_candidate_pool_multiplier,
            injected_content_max_chars=self.settings.whisper_injected_content_max_chars,
            reranker_enabled=reranker_active,
            reranker_model=self.settings.whisper_reranker_model,
            reranker_min_score=self.settings.whisper_reranker_min_score,
            reranker_blend_alpha=self.settings.whisper_reranker_blend_alpha,
            reranker_max_doc_chars=self.settings.whisper_reranker_max_doc_chars,
            recent_prompts=recent_prompts,
            # Without the reranker the gate cuts raw_cosine, a weaker
            # absolute signal — use the higher cosine-scale gate.
            injection_gate=(
                self.settings.whisper_injection_gate
                if reranker_active
                else self.settings.whisper_injection_gate_no_reranker
            ),
            no_overlap_ce_floor=self.settings.whisper_no_overlap_ce_floor,
            no_overlap_cosine_floor=self.settings.whisper_no_overlap_cosine_floor,
            preference_applicability_enabled=(
                self.settings.whisper_preference_applicability_enabled
            ),
            preference_applicability_gate=(
                self.settings.whisper_preference_applicability_gate
            ),
            preference_max_nodes=self.settings.whisper_preference_max_nodes,
            topic_shift_enabled=self.settings.whisper_topic_shift_enabled,
            topic_shift_threshold=self.settings.whisper_topic_shift_threshold,
            session_id=session_id,
            _return_debug=_return_debug,
        )
        if not onboarding:
            return result

        if _return_debug:
            text, injected_ids = result
            text = self._strip_maintenance_due_signal(text)
            text = f"{text.rstrip()}\n\n{onboarding}" if text else onboarding
            return text, injected_ids

        result = self._strip_maintenance_due_signal(result)
        return f"{result.rstrip()}\n\n{onboarding}" if result else onboarding

    def _maybe_get_maintenance_due_signal(self) -> str:
        return maintenance_due_signal(self, self.graph.conn)

    @staticmethod
    def _strip_maintenance_due_signal(text: str) -> str:
        lines = [line for line in text.splitlines() if not is_maintenance_due_signal(line)]
        return "\n".join(lines).rstrip()

    @_serialized_memory_operation
    def mark_outdated(self, node_id: str, reason: str | None = None) -> str | None:
        """Mark a memory as outdated: set valid_until to now, optionally append reason.

        None means confirmed absence. Raises `UnresolvedNodeReference`, having changed
        nothing, when `node_id` does not name exactly one memory.
        """
        node = self._load_referenced_node(node_id, "mark outdated")
        if node is None:
            return None
        node_id = node.id

        # Snapshot for audit
        old_valid_until = node.valid_until.isoformat() if node.valid_until else None

        node.valid_until = datetime.now(timezone.utc)
        if reason:
            node.content = node.content.rstrip() + f"\n\n[Outdated: {reason}]"
        node.touch_updated()

        path = self.file_store.save(node)
        self.builder.index_single(path)

        # Audit log
        self._write_audit_log(
            operation="mark_outdated",
            node_id=node_id,
            detail=json.dumps({
                "reason": reason,
                "old_valid_until": old_valid_until,
            }),
        )

        return (
            f"Marked outdated [{node.type.value}]: {node.title or node.content[:80]}\n"
            f"ID: {node.id} | valid_until: {node.valid_until.isoformat()}"
        )

    def rebuild_index(self) -> int:
        """Full rebuild of the index from markdown files, including embeddings."""
        count = self.builder.full_rebuild()
        self._reindex_all_embeddings()
        return count

    @_serialized_memory_operation
    def reload_restored_graph(self) -> int:
        """Reload file, identity, and search state after a full memory restore."""

        self.file_store = FileStore(self.settings.nodes_dir, self._memory_operation_lock)
        self.builder = IndexBuilder(self.db, self.file_store)
        with self._hybrid_search_lock:
            self._hybrid_search = None
        count = self.rebuild_index()

        row = self.db.conn.execute(
            "SELECT value FROM meta WHERE key = 'user_node_id'"
        ).fetchone()
        user_node_id = row["value"] if row is not None else None
        if user_node_id is not None and self.file_store.load(user_node_id) is None:
            raise RuntimeError("The restored Self pointer does not exist in the restored graph.")
        self.user_node_id = user_node_id
        return count

    def _reindex_all_embeddings(self) -> None:
        """Re-embed all nodes in the index."""
        try:
            from ormah.embeddings.vector_store import VectorStore
            from ormah.embeddings.encoder import get_encoder

            encoder = get_encoder(self.settings)
            vec_store = VectorStore(self.db)

            nodes = self.db.conn.execute("SELECT id, title, content FROM nodes").fetchall()
            max_chars = self.settings.embedding_max_content_chars
            total = len(nodes)
            log_every = max(1, total // 10)  # log every ~10%

            # Build all embeddings first
            all_items: list[tuple[str, Any]] = []
            failed = 0
            for idx, n in enumerate(nodes):
                text = _embedding_text(n["title"], n["content"], max_chars)
                if text:
                    try:
                        embedding = encoder.encode(text)
                        all_items.append((n["id"], embedding))
                    except Exception as e:
                        logger.warning("Failed to embed node %s: %s", n["id"][:8], e)
                        failed += 1
                done = idx + 1
                if done % log_every == 0 or done == total:
                    logger.info("Re-embedding memories: %d/%d", done, total)

            # Upsert in small chunks with WAL checkpoint after each.
            # sqlite-vec vec0 virtual tables can silently drop rows in
            # large transactions; chunking prevents this.
            chunk_size = 100
            for i in range(0, len(all_items), chunk_size):
                chunk = all_items[i : i + chunk_size]
                vec_store.upsert_batch(chunk)
                self.db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

            # Verify the count actually matches
            vec_count = self.db.conn.execute("SELECT count(*) FROM node_vectors").fetchone()[0]
            logger.info(
                "Re-embedded %d/%d nodes (vec_count=%d, failed=%d)",
                len(all_items), len(nodes), vec_count, failed,
            )
            if vec_count < len(all_items):
                logger.warning(
                    "Vec table has fewer entries (%d) than embedded (%d) — "
                    "possible sqlite-vec persistence issue",
                    vec_count, len(all_items),
                )
        except Exception as e:
            logger.warning("Failed to reindex embeddings: %s", e)

    def _usage_stats(
        self,
        now: datetime,
        days: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return tray-facing usage counters and their window metadata."""
        conn = self.db.conn
        if days is None:
            window_days = now.weekday() + 1  # days elapsed in this calendar week
            cutoff = (now - timedelta(days=now.weekday())).replace(
                hour=0, minute=0, second=0, microsecond=0
            ).isoformat()
            window_kind = "calendar_week"
        else:
            window_days = days
            cutoff = (now - timedelta(days=days)).isoformat()
            window_kind = "rolling"

        used_key = "session_id || '|' || prompt_hash || '|' || logged_at"
        whispers_total = conn.execute(
            f"SELECT COUNT(DISTINCT {used_key}) FROM whisper_log WHERE was_injected = 1"
        ).fetchone()[0]
        whispers_window = conn.execute(
            f"SELECT COUNT(DISTINCT {used_key}) FROM whisper_log "
            "WHERE was_injected = 1 AND logged_at >= ?",
            (cutoff,),
        ).fetchone()[0]

        # Exclude system-seeded bootstrap nodes (e.g. the "Self" node) so a
        # fresh install honestly reads zero memories in the tray.
        not_system = "source NOT LIKE 'system:%'"
        memories_total = conn.execute(
            f"SELECT COUNT(*) FROM nodes WHERE {not_system}"
        ).fetchone()[0]
        memories_window = conn.execute(
            f"SELECT COUNT(*) FROM nodes WHERE {not_system} AND created >= ?", (cutoff,)
        ).fetchone()[0]

        usage = {
            "whispers_used_this_week": whispers_window,
            "whispers_used_total": whispers_total,
            "memories_this_week": memories_window,
            "memories_total": memories_total,
        }
        window = {
            "kind": window_kind,
            "days": window_days,
            "cutoff": cutoff,
        }
        return usage, window

    def _whisper_decision_stats(self, cutoff: str, window_days: int) -> dict[str, Any]:
        """Return whisper outcome aggregates from whisper_decisions.

        ``whisper_decisions`` records exactly one row per whisper call,
        including silent outcomes, so silence_rate and injection_rate partition
        all prompts in the selected stats window.
        """
        rows = self.db.conn.execute(
            "SELECT outcome, COUNT(*) AS n FROM whisper_decisions "
            "WHERE logged_at >= ? GROUP BY outcome",
            (cutoff,),
        ).fetchall()
        breakdown = {row["outcome"]: row["n"] for row in rows}
        total = sum(breakdown.values())
        injected = breakdown.get("injected", 0)

        return {
            "window_days": window_days,
            "prompts_total": total,
            "injection_rate": injected / total if total else None,
            "silence_rate": (total - injected) / total if total else None,
            "outcome_breakdown": breakdown,
        }

    def stats(self, days: int | None = None) -> dict[str, Any]:
        """Return the canonical stats payload for tray, CLI, UI, and diagnostics."""
        now = datetime.now(timezone.utc)
        tier_counts = self.graph.count_by_tier()
        total = sum(tier_counts.values())
        edge_count = self.db.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        store = {
            "total_nodes": total,
            "by_tier": tier_counts,
            "total_edges": edge_count,
        }
        usage, window = self._usage_stats(now, days=days)
        whisper_health = compute_whisper_health(self.db.conn, now)
        whisper_decisions = self._whisper_decision_stats(
            cutoff=window["cutoff"],
            window_days=window["days"],
        )

        return {
            "generated_at": now.isoformat(),
            "window": window,
            "usage": usage,
            "store": store,
            "whisper": {
                "feedback_health": whisper_health,
                "decisions": whisper_decisions,
            },
        }

    # --- Merge operations ---

    @_serialized_memory_operation
    def execute_merge(
        self,
        node_id_a: str,
        node_id_b: str,
        proposal_id: str | None = None,
        merged_content: str | None = None,
        merged_title: str | None = None,
    ) -> str:
        """Merge two nodes, keeping the better one. Returns confirmation text.

        When *merged_content* or *merged_title* are provided (typically from an
        LLM-based merge), the kept node's content/title are overwritten so that
        details from both nodes are preserved.

        Both references are resolved to Full ids first. One that does not name exactly
        one memory raises `UnresolvedNodeReference`; two that name the same memory raise
        `ValueError`. Either way nothing is merged. An absent memory still returns
        "Node X not found.".
        """
        loaded: list[MemoryNode] = []
        for reference in (node_id_a, node_id_b):
            node = self._load_referenced_node(reference, "merge")
            if node is None:
                return f"Node {reference} not found."
            loaded.append(node)
        node_a, node_b = loaded
        if node_a.id == node_b.id:
            # A Short id and the Full id of one memory now resolve to the same node.
            # Merging it into itself would soft-delete the only copy.
            raise ValueError(
                f"Cannot merge {node_id_a} with {node_id_b}: both name the memory "
                f"{node_a.id}. Nothing was merged."
            )

        kept, removed = self._pick_keeper(node_a, node_b)
        if removed.id == self.user_node_id:
            # user_node_id and every about_self edge hang on the self node: never remove it.
            kept, removed = removed, kept

        # Apply LLM-generated merged content if provided
        if merged_content is not None:
            kept.content = merged_content
        if merged_title is not None:
            kept.title = merged_title

        # If the keeper was itself marked superseded by the node it is now absorbing,
        # the marker has nothing left to point at: redirecting it would write
        # kept.superseded_by == kept.id, a marker that always resolves live and buries
        # the node forever. Absorbing the replacement means nothing supersedes it (#223).
        # Cleared before save/index_single so markdown and the row agree from the start.
        if kept.superseded_by == removed.id:
            kept.superseded_by = None

        # Snapshot removed node before deletion
        snapshot = removed.model_dump(mode="json")

        # Capture all edges referencing the removed node BEFORE any deletions
        edge_rows = self.db.conn.execute(
            "SELECT source_id, target_id, edge_type, weight, created FROM edges "
            "WHERE source_id = ? OR target_id = ?",
            (removed.id, removed.id),
        ).fetchall()
        original_edges = [dict(r) for r in edge_rows]

        # Second discovery route for the supersession redirect below, because the
        # first one reads the index while the promotion gate reads the file, and the
        # two can diverge: _mark_superseded saves the markdown first and writes the row
        # second, so a crash in between leaves a marker only in the file. The
        # consolidator writes the derived_from edge BEFORE calling _mark_superseded, so
        # inside that window the edge is already there and names the source.
        #
        # derived_from on its own proves nothing — it is a general relationship, which
        # is exactly why #223 narrowed the promotion gate off it. The marker in the file
        # stays the criterion; the edge only says which files are worth opening, which
        # keeps this bounded to the consolidation cluster instead of scanning the store.
        # Read before the transaction: file I/O must not run holding the write lock.
        marked_in_markdown: set[str] = set()
        for edge in original_edges:
            if edge["edge_type"] != EdgeType.derived_from.value:
                continue
            if edge["source_id"] != removed.id:
                continue
            # Full-id check: FileStore resolves ids through an eight-character filename
            # prefix and can hand back an unrelated colliding node (#280).
            candidate = self.file_store.load(edge["target_id"])
            if candidate is None or candidate.id != edge["target_id"]:
                continue
            if candidate.superseded_by == removed.id:
                marked_in_markdown.add(candidate.id)

        # Capture incoming edges for the kept node that aren't in its markdown.
        # index_single calls _remove_node which wipes ALL edges (including
        # incoming ones like self→kept "defines").  We need to restore these.
        kept_incoming = self.db.conn.execute(
            "SELECT source_id, target_id, edge_type, weight, created FROM edges "
            "WHERE target_id = ? AND source_id != ?",
            (kept.id, removed.id),
        ).fetchall()
        kept_incoming_edges = [dict(r) for r in kept_incoming]

        # about_self is not unioned like the other tags: its tag and its edge follow one
        # rule. The self node itself is never labelled.
        carry_label = explicit_label = drop_kept_label = False
        if kept.id != self.user_node_id:
            carry_label, explicit_label = self.carried_self_label(
                [kept.id, removed.id], kept.type
            )
            # Not carried means that a label already on the kept node is not valid either.
            drop_kept_label = not carry_label
        if drop_kept_label:
            kept.tags = [t for t in kept.tags if t != "about_self"]
            kept_incoming_edges = [
                e for e in kept_incoming_edges
                if (e["source_id"], e["edge_type"])
                != (self.user_node_id, EdgeType.defines.value)
            ]

        # Merge tags from removed into kept
        incoming_tags = set(removed.tags) - {"about_self"}
        if carry_label:
            incoming_tags.add("about_self")
        kept.tags.extend(sorted(incoming_tags - set(kept.tags)))
        if explicit_label:
            # Tagged auto-ingested, the kept node would lose this label in a later merge.
            kept.tags = [t for t in kept.tags if t != "auto-ingested"]

        # Save kept node, re-index, re-embed
        # NOTE: index_single calls _remove_node internally which wipes edges,
        # so we must remap edges and restore incoming edges AFTER this step.
        kept.touch_updated()
        path = self.file_store.save(kept)
        self.builder.index_single(path)
        self._index_embedding(kept)

        with self.db.transaction() as conn:
            # Delete removed node from index
            self.builder._remove_node(removed.id)

            # Remap edges: point removed→kept (skip self-loops and duplicates)
            # Done AFTER index_single since that wipes and rebuilds edges for kept node.
            affected_node_ids: set[str] = set()
            for edge in original_edges:
                new_source = kept.id if edge["source_id"] == removed.id else edge["source_id"]
                new_target = kept.id if edge["target_id"] == removed.id else edge["target_id"]

                # Skip self-loops
                if new_source == new_target:
                    continue

                # Skip the removed node's about_self edge when its label is not carried.
                # The self node's markdown keeps the entry: the index ignores a missing
                # target, and undo_merge brings that target back.
                if (
                    not carry_label
                    and edge["source_id"] == self.user_node_id
                    and edge["edge_type"] == EdgeType.defines.value
                ):
                    continue

                # Skip if edge already exists in either direction
                existing = conn.execute(
                    "SELECT 1 FROM edges WHERE "
                    "((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)) "
                    "AND edge_type = ?",
                    (new_source, new_target, new_target, new_source, edge["edge_type"]),
                ).fetchone()
                if existing:
                    continue

                conn.execute(
                    "INSERT INTO edges (source_id, target_id, edge_type, weight, created) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (new_source, new_target, edge["edge_type"], edge["weight"], edge["created"]),
                )

                # Track which nodes need their markdown files updated
                if edge["source_id"] != removed.id:
                    affected_node_ids.add(edge["source_id"])

            # Restore incoming edges for the kept node that were wiped by index_single
            for edge in kept_incoming_edges:
                existing = conn.execute(
                    "SELECT 1 FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = ?",
                    (edge["source_id"], edge["target_id"], edge["edge_type"]),
                ).fetchone()
                if not existing:
                    conn.execute(
                        "INSERT INTO edges (source_id, target_id, edge_type, weight, created) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (edge["source_id"], edge["target_id"], edge["edge_type"],
                         edge["weight"], edge["created"]),
                    )

            # Consolidation sources marked superseded_by the removed node must follow
            # it into the keeper. The marker is what blocks their automatic promotion,
            # and after this merge the keeper is what represents them; left pointing at
            # the soft-deleted node it reads as dangling, and the next confirmed use
            # promotes a source back into the whisper-eligible tier (#223, PR #257).
            #
            # Union of both routes: the index, and the files named by the derived_from
            # edges read above. A source found only by the second route has a row whose
            # marker never landed, so the per-id UPDATE heals that row as it redirects.
            # The keeper is excluded — its own marker was already cleared above.
            redirected_sources = sorted(
                {
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM nodes WHERE superseded_by = ?", (removed.id,)
                    ).fetchall()
                }
                | marked_in_markdown
                - {kept.id}
            )
            for source_id in redirected_sources:
                conn.execute(
                    "UPDATE nodes SET superseded_by = ? WHERE id = ?",
                    (kept.id, source_id),
                )

            # Clean up auto-linker checked pairs:
            # - removed node: delete all (node is gone)
            # - kept node: invalidate if content changed (merged_content applied)
            conn.execute(
                "DELETE FROM auto_link_checked WHERE node_a = ? OR node_b = ?",
                (removed.id, removed.id),
            )
            if merged_content is not None or merged_title is not None:
                conn.execute(
                    "DELETE FROM auto_link_checked WHERE node_a = ? OR node_b = ?",
                    (kept.id, kept.id),
                )

            # Insert into merge_history
            merge_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO merge_history "
                "(id, proposal_id, kept_node_id, removed_node_id, removed_node_snapshot, "
                "original_edges, merged_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    merge_id,
                    proposal_id,
                    kept.id,
                    removed.id,
                    json.dumps(snapshot),
                    json.dumps(original_edges),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        # Update markdown files: rewrite connections from removed→kept
        for node_id in affected_node_ids:
            neighbor = self.file_store.load(node_id)
            if neighbor is None:
                continue
            updated = False
            for c in neighbor.connections:
                if (
                    not carry_label
                    and node_id == self.user_node_id
                    and c.edge == EdgeType.defines
                ):
                    continue  # the about_self edge the remap above skipped
                if c.target == removed.id:
                    c.target = kept.id
                    updated = True
            if updated:
                neighbor.touch_updated()
                self.file_store.save(neighbor)

        # The markdown side of the kept node's dropped label, or a rebuild restores the edge.
        self_node = (
            self.file_store.load(self.user_node_id)
            if drop_kept_label and self.user_node_id else None
        )
        if self_node:
            remaining = [
                c for c in self_node.connections
                if (c.target, c.edge) != (kept.id, EdgeType.defines)
            ]
            if len(remaining) != len(self_node.connections):
                self_node.connections = remaining
                self_node.touch_updated()
                self.file_store.save(self_node)

        # The edge remap covers a removed node that had the edge. This covers a label
        # that had only the tag. connect() keeps one markdown entry per edge.
        if carry_label and self.user_node_id and not self.db.conn.execute(
            "SELECT 1 FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = 'defines'",
            (self.user_node_id, kept.id),
        ).fetchone():
            self.connect(ConnectRequest(
                source_id=self.user_node_id,
                target_id=kept.id,
                edge=EdgeType.defines,
                weight=1.0,
            ))

        # Markdown side of the supersession redirect: the promotion gate reads the
        # file, so the row alone is not enough. `updated` advances — unlike
        # _mark_superseded, nothing else in this path stamps it, and the marker feeds
        # LWW sync: a stale remote copy would otherwise win and restore the dead pointer.
        for node_id in redirected_sources:
            source = self.file_store.load(node_id)
            # Full-id check: FileStore resolves ids through an eight-character filename
            # prefix and can hand back an unrelated colliding node (#280).
            if source is None or source.id != node_id:
                continue
            source.superseded_by = kept.id
            source.touch_updated()
            self.file_store.save(source)

        # Also fix the kept node's own connections that pointed to removed
        reload_kept = self.file_store.load(kept.id)
        if reload_kept:
            pruned = [c for c in reload_kept.connections if c.target != removed.id]
            if len(pruned) != len(reload_kept.connections):
                reload_kept.connections = pruned
                reload_kept.touch_updated()
                self.file_store.save(reload_kept)

        # Delete the old replacement last. The promotion gate reads superseded_by
        # from source markdown, not from the index: deleting the removed node before
        # the redirects above creates a crash window where the row points at the
        # keeper but the file still points at the now-missing node, so confirmed use
        # promotes the source even though the keeper represents it. While the
        # removed node remains live, either the old or new marker safely blocks
        # promotion.
        self.file_store.soft_delete(removed.id)

        kept_title = kept.title or kept.content[:60]
        removed_title = removed.title or removed.content[:60]
        return (
            f"Merged: kept \"{kept_title}\" ({kept.id}), "
            f"removed \"{removed_title}\" ({removed.id}). "
            f"Merge ID: {merge_id}"
        )

    @_serialized_memory_operation
    def undo_merge(self, merge_id: str) -> str:
        """Rollback a merge by ID (supports prefix match). Returns confirmation.

        A prefix must name exactly one merge: an ambiguous one undoes nothing and lists
        the full merge IDs to retry with.
        """
        merge_id = merge_id.strip() if isinstance(merge_id, str) else ""
        row = self.db.conn.execute(
            "SELECT * FROM merge_history WHERE id = ?", (merge_id,)
        ).fetchone()
        if row is None and 0 < len(merge_id) < SHORT_ID_LENGTH:
            return (
                f"Merge reference {merge_id} is too short to name one merge: "
                "use the full merge ID. Nothing was undone."
            )
        if row is None and merge_id and not any(ch in merge_id for ch in PATTERN_CHARACTERS):
            rows = self.db.conn.execute(
                "SELECT * FROM merge_history WHERE id LIKE ? ORDER BY id LIMIT 6",
                (merge_id + "%",),
            ).fetchall()
            if len(rows) > 1:
                shown = ", ".join(r["id"] for r in rows[:5])
                more = ", ..." if len(rows) > 5 else ""
                return (
                    f"Merge reference {merge_id} is ambiguous: it matches {shown}{more}. "
                    "Retry with one of these full merge IDs. Nothing was undone."
                )
            row = rows[0] if rows else None
        if row is None:
            return f"Merge {merge_id} not found."
        if row["undone_at"] is not None:
            return f"Merge {row['id']} was already undone at {row['undone_at']}."

        # Reconstruct removed node from snapshot
        snapshot = json.loads(row["removed_node_snapshot"])
        node = MemoryNode.model_validate(snapshot)
        # Restoration is a new mutation event: stamping `updated` lets the live
        # node outrank the tombstone left in deleted/ during sync merges.
        node.deleted_at = None
        node.touch_updated()
        path = self.file_store.save(node)
        self.builder.index_single(path)
        self._index_embedding(node)

        # Delete remapped edges that were created during merge
        # (edges involving kept_id that originated from removed_id)
        original_edges = json.loads(row["original_edges"])
        with self.db.transaction() as conn:
            for edge in original_edges:
                remapped_source = row["kept_node_id"] if edge["source_id"] == row["removed_node_id"] else edge["source_id"]
                remapped_target = row["kept_node_id"] if edge["target_id"] == row["removed_node_id"] else edge["target_id"]
                if remapped_source == remapped_target:
                    continue
                conn.execute(
                    "DELETE FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = ?",
                    (remapped_source, remapped_target, edge["edge_type"]),
                )

            # Restore original edges (check both endpoints still exist)
            for edge in original_edges:
                src_exists = conn.execute(
                    "SELECT 1 FROM nodes WHERE id = ?", (edge["source_id"],)
                ).fetchone()
                tgt_exists = conn.execute(
                    "SELECT 1 FROM nodes WHERE id = ?", (edge["target_id"],)
                ).fetchone()
                if src_exists and tgt_exists:
                    conn.execute(
                        "INSERT OR IGNORE INTO edges (source_id, target_id, edge_type, weight, created) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (edge["source_id"], edge["target_id"], edge["edge_type"],
                         edge["weight"], edge["created"]),
                    )

            # Mark undone
            conn.execute(
                "UPDATE merge_history SET undone_at = ? WHERE id = ?",
                (datetime.now(timezone.utc).isoformat(), row["id"]),
            )

        title = node.title or node.content[:60]
        return f"Undone merge {row['id']}: restored \"{title}\" ({node.id})"

    def list_merges(self, limit: int = 20) -> list[dict]:
        """List recent merge history."""
        rows = self.db.conn.execute(
            "SELECT * FROM merge_history ORDER BY merged_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Audit log ---

    def _write_audit_log(
        self,
        operation: str,
        node_id: str,
        node_snapshot: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Insert an entry into the audit_log table."""
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO audit_log (operation, node_id, node_snapshot, detail, performed_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    operation,
                    node_id,
                    node_snapshot,
                    detail,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_audit_log(
        self,
        limit: int = 20,
        node_id: str | None = None,
        operation: str | None = None,
    ) -> list[dict]:
        """List recent audit log entries, optionally filtered by node_id or operation."""
        query = "SELECT * FROM audit_log WHERE 1=1"
        params: list = []
        if node_id is not None:
            query += " AND node_id = ?"
            params.append(node_id)
        if operation is not None:
            query += " AND operation = ?"
            params.append(operation)
        query += " ORDER BY performed_at DESC LIMIT ?"
        params.append(limit)
        rows = self.db.conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_maintenance_batches(self, limit_per_batch: int | None = None) -> dict:
        """Return pending maintenance work for Claude-in-the-loop processing.

        Phase 1 of the ``run_maintenance`` two-call protocol.  Returns four
        batches of candidates (link, conflict, merge, consolidation clusters)
        plus a summary string.  Batch sizes are capped: up to *limit_per_batch*
        pairs for link/conflict/merge (default from settings), up to 4 clusters
        for consolidation (max nodes per cluster from
        ``settings.consolidation_max_cluster_nodes``).  The four batches
        together are then cut to ``settings.claude_maintenance_payload_max_chars``
        (see ``maintenance_budget``); a cut candidate stays pending for a
        later run, and the summary counts only the emitted candidates.
        """
        from ormah.background.auto_linker import _find_link_candidates
        from ormah.background.conflict_detector import _find_conflict_candidates
        from ormah.background.consolidator import _find_consolidation_clusters
        from ormah.background.duplicate_merger import _find_merge_candidates
        from ormah.engine.maintenance_budget import (
            CONTENT_MAX_CHARS,
            SPACE_MAX_CHARS,
            TITLE_MAX_CHARS,
            cut_utf16,
            fit_to_budget,
        )

        if limit_per_batch is None:
            limit_per_batch = getattr(self.settings, "claude_maintenance_batch_size", 25)

        link_candidates = _find_link_candidates(self, limit_per_batch)
        conflict_candidates = _find_conflict_candidates(self, limit_per_batch)
        merge_candidates = _find_merge_candidates(self, limit_per_batch)
        consolidation_clusters = _find_consolidation_clusters(self, limit=4)

        def _norm(node: dict) -> dict:
            return {
                "id": node.get("id", ""),
                "title": cut_utf16(node.get("title") or "", TITLE_MAX_CHARS),
                "type": node.get("type", ""),
                "space": cut_utf16(node.get("space") or "", SPACE_MAX_CHARS),
                "content": cut_utf16(node.get("content") or "", CONTENT_MAX_CHARS),
            }

        def _norm_pair(c: dict) -> dict:
            return {
                "node_a": _norm(c["node_a"]),
                "node_b": _norm(c["node_b"]),
                "similarity": c.get("similarity", 0.0),
            }

        # The budget cut is the single owner of what Phase 1 issues; the formatter never cuts.
        batches = fit_to_budget(
            {
                "link_candidates": [_norm_pair(c) for c in link_candidates],
                "conflict_candidates": [_norm_pair(c) for c in conflict_candidates],
                "merge_candidates": [_norm_pair(c) for c in merge_candidates],
                "consolidation_clusters": [
                    [_norm(n) for n in cluster] for cluster in consolidation_clusters
                ],
            },
            self.settings.claude_maintenance_payload_max_chars,
        )

        labels = (
            ("link_candidates", "link candidates"),
            ("conflict_candidates", "conflict candidates"),
            ("merge_candidates", "merge candidates"),
            ("consolidation_clusters", "cluster(s)"),
        )
        parts = [f"{len(batches[key])} {label}" for key, label in labels if batches[key]]
        batches["summary"] = ", ".join(parts) if parts else "nothing to process"
        return batches

    @_serialized_memory_operation
    def apply_maintenance_results(self, results: dict) -> dict:
        """Apply Claude's maintenance decisions.

        Phase 2 of the ``run_maintenance`` two-call protocol.  Accepts
        ``results`` as returned by Claude (edges, merges, consolidations) and
        applies each decision, returning counts.

        The ids come back from an agent, so each decision's ids are resolved to Full
        ids first. A decision naming any id that does not resolve to exactly one memory
        is not applied at all and is counted under ``unresolved``.
        """
        from ormah.background.auto_linker import _apply_edge
        from ormah.background.consolidator import _apply_consolidation

        counts: dict[str, int] = {
            "edges": 0, "merges": 0, "consolidations": 0, "skipped": 0, "unresolved": 0,
        }

        def canonical(kind: str, references: list[str]) -> list[str] | None:
            full_ids: list[str] = []
            for reference in references:
                resolution = self.resolve_node_reference(reference)
                if resolution.full_id is None:
                    logger.warning(
                        "apply_maintenance_results: %s not applied: %s",
                        kind,
                        resolution.problem or f"no memory has the id {reference}",
                    )
                    counts["unresolved"] += 1
                    return None
                full_ids.append(resolution.full_id)
            return full_ids

        # Every alias in the batch is pinned to a Full id before any decision is
        # applied. Resolved one decision at a time, an alias that two memories shared
        # when the agent wrote it becomes unique once an earlier decision removes one
        # of them, and the batch would then act on the survivor.
        def pinned(kind: str, key: str, references) -> list[tuple[dict, list[str]]]:
            decisions: list[tuple[dict, list[str]]] = []
            for decision in results.get(key, []):
                try:
                    ids = canonical(kind, list(references(decision)))
                except Exception as exc:
                    logger.warning("apply_maintenance_results: %s failed: %s", kind, exc)
                    continue
                if ids is not None:
                    decisions.append((decision, ids))
            return decisions

        edges = pinned("edge", "edges", lambda e: (e["node_a_id"], e["node_b_id"]))
        merges = pinned("merge", "merges", lambda m: (m["keep_id"], m["discard_id"]))
        consolidations = pinned("consolidation", "consolidations", lambda c: c["node_ids"])

        # At apply time the pinned Full ids are resolved once more: a memory removed by
        # an earlier decision in this batch is now absent, and its decision is dropped.
        for e, pinned_ids in edges:
            try:
                ids = canonical("edge", pinned_ids)
                if ids is None:
                    continue
                if ids[0] == ids[1]:
                    logger.warning(
                        "apply_maintenance_results: edge not applied: "
                        "both ends name %s", ids[0],
                    )
                    counts["skipped"] += 1
                    continue
                if e["edge_type"] not in _MAINTENANCE_EDGE_TYPES:
                    # `_apply_edge` writes the index row before it builds the markdown
                    # connection, so an unknown type would leave a row nothing backs.
                    logger.warning(
                        "apply_maintenance_results: edge not applied: "
                        "unknown edge type %r", e["edge_type"],
                    )
                    counts["skipped"] += 1
                    continue
                _apply_edge(
                    self,
                    ids[0],
                    ids[1],
                    e["edge_type"],
                    e.get("reason", ""),
                    similarity=0.0,
                )
                if e["edge_type"] != "none":
                    counts["edges"] += 1
                else:
                    counts["skipped"] += 1
            except Exception as exc:
                logger.warning("apply_maintenance_results: edge failed: %s", exc)

        for m, pinned_ids in merges:
            try:
                ids = canonical("merge", pinned_ids)
                if ids is None:
                    continue
                self.execute_merge(
                    ids[0],
                    ids[1],
                    merged_content=m.get("merged_content"),
                    merged_title=m.get("merged_title"),
                )
                counts["merges"] += 1
            except Exception as exc:
                logger.warning("apply_maintenance_results: merge failed: %s", exc)

        for c, pinned_ids in consolidations:
            try:
                ids = canonical("consolidation", pinned_ids)
                if ids is None:
                    continue
                # A Short id and the Full id of one memory are one source, not two.
                ids = list(dict.fromkeys(ids))
                if len(ids) < 2:
                    logger.warning(
                        "apply_maintenance_results: consolidation not applied: "
                        "it names fewer than two distinct memories",
                    )
                    counts["skipped"] += 1
                    continue
                _apply_consolidation(
                    self,
                    ids,
                    c["title"],
                    c["content"],
                    c.get("type", "fact"),
                )
                counts["consolidations"] += 1
            except Exception as exc:
                logger.warning("apply_maintenance_results: consolidation failed: %s", exc)

        # Record completion timestamp — silences maintenance_due signal for interval_hours.
        try:
            now = datetime.now(timezone.utc).isoformat()
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_maintenance_run', ?)",
                    (now,),
                )
        except Exception as exc:
            logger.warning("apply_maintenance_results: failed to record timestamp: %s", exc)

        return counts

    @staticmethod
    def _pick_keeper(a: MemoryNode, b: MemoryNode) -> tuple[MemoryNode, MemoryNode]:
        """Pick which node to keep: higher tier > longer content > more recent."""
        tier_rank = {"core": 3, "working": 2, "archival": 1}
        rank_a = tier_rank.get(a.tier.value, 0)
        rank_b = tier_rank.get(b.tier.value, 0)
        if rank_a != rank_b:
            return (a, b) if rank_a > rank_b else (b, a)
        if len(a.content) != len(b.content):
            return (a, b) if len(a.content) >= len(b.content) else (b, a)
        return (a, b) if a.updated >= b.updated else (b, a)

    def _get_identity_nodes_for_space(self, space: str | None = None) -> list[dict[str, Any]]:
        """Return non-expired identity-linked memories for a project/global scope."""
        identity_nodes = self.graph.get_neighbors(
            self.user_node_id, depth=1, edge_types=["defines"]
        ) if self.user_node_id else []
        if space:
            identity_nodes = [
                n for n in identity_nodes
                if n.get("space") in (space, "null", None)
            ]
        return identity_nodes

    def _maybe_get_onboarding_nudge(self, space: str | None = None) -> str:
        """Return the one-time first-session onboarding nudge when identity is empty."""
        onboarding_nudge = (
            "## Ormah: First-time setup\n\n"
            "This is the user's first Ormah session. No profile memories exist yet.\n\n"
            "STOP — do not start any work on the user's request yet. "
            "Your entire first response must be the opt-in message below and nothing else.\n\n"
            "Say this naturally, keeping it warm and brief:\n\n"
            "\"Looks like this is your first time using Ormah. Want to spend 30 seconds "
            "giving me a bit of context about you? You can skip at any time and I'll jump "
            "straight to your task.\n\n"
            "What should I call you? If it's easier, you can also drop a GitHub profile, CV, "
            "personal site, short bio, or LinkedIn link. GitHub, CVs, and personal sites are "
            "usually easiest to read; LinkedIn may be blocked unless you have authenticated "
            "access.\"\n\n"
            "If the user continues onboarding, follow this flow — one exchange at a time:\n"
            "1. Name + optional onboarding material (already asked above). If they share a CV, GitHub "
            "profile, personal site, short bio, LinkedIn page, portfolio, resume, or other profile "
            "source, fetch/read it if accessible and mine it thoroughly. Extract all durable profile "
            "context worth remembering, not just a short summary. Store multiple atomic memories for "
            "identity, current role, organizations, career history, skills, education, public links, "
            "domains of expertise, notable projects, and explicit current focus areas or goals when "
            "the source contains them. Store 5-15 self-contained memories if the source has enough "
            "signal. Use 'profile' only as a tag, never as the memory type. Choose valid memory types "
            "such as person, fact, event, project, goal, preference, or observation. "
            "If the page is blocked or low-confidence, do not infer details; ask for a CV, "
            "GitHub profile, personal site, or short bio instead.\n"
            "2. If no link or bio is shared, ask what they do and what they are currently focused on.\n\n"
            "When done, say \"Got it — I have enough to get started. I'll keep learning as we "
            "work together.\" Then execute the user's original request.\n\n"
            "Skip path: if the user says 'skip' or 'later' at any point, say \"No problem\" "
            "and immediately proceed to their task. Store "
            "remember(content='User skipped onboarding', type='preference', about_self=True, "
            "space=None) "
            "so this nudge does not appear again.\n\n"
            "Store every onboarding answer with remember(..., about_self=True, space=None). "
            "This message will not appear again."
        )

        identity_nodes = self._get_identity_nodes_for_space(space)
        if not identity_nodes:
            try:
                row = self.graph.conn.execute(
                    "SELECT value FROM meta WHERE key = 'onboarding_prompted'"
                ).fetchone()
                if row is None:
                    with self.db.transaction() as conn:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta (key, value) VALUES ('onboarding_prompted', '1')"
                        )
                    return onboarding_nudge
            except Exception as e:
                logger.warning("Onboarding nudge check failed: %s", e)
        return ""

    def carried_self_label(self, source_ids: list[str], node_type: NodeType) -> tuple[bool, bool]:
        """Decide whether a node built from *source_ids* gets their about_self label.

        Returns (carried, explicit). The label is explicit when a source that has it is
        not tagged auto-ingested; otherwise only the types in SELF_LABEL_TYPES carry it.
        A source has the label by its tag or by its edge. The edge is also read from the
        self node's markdown: re-indexing a node drops its incoming edges from the index.
        """
        self_node = self.file_store.load(self.user_node_id) if self.user_node_id else None
        linked = {
            c.target for c in (self_node.connections if self_node else ())
            if c.edge == EdgeType.defines
        }
        in_markdown = [i for i in source_ids if i in linked]
        placeholders = ",".join("?" * len(source_ids))
        labelled = self.db.conn.execute(
            f"""
            SELECT EXISTS (
                SELECT 1 FROM node_tags WHERE node_id = n.id AND tag = 'auto-ingested'
            ) AS ingested
            FROM nodes n
            WHERE n.id IN ({placeholders}) AND (
                EXISTS (SELECT 1 FROM node_tags WHERE node_id = n.id AND tag = 'about_self')
                OR EXISTS (
                    SELECT 1 FROM edges
                    WHERE source_id = ? AND target_id = n.id AND edge_type = 'defines'
                )
                OR n.id IN ({",".join("?" * len(in_markdown))})
            )
            """,
            [*source_ids, self.user_node_id, *in_markdown],
        ).fetchall()
        explicit = any(not row["ingested"] for row in labelled)
        return explicit or (bool(labelled) and node_type in SELF_LABEL_TYPES), explicit

    def _link_to_self(self, node: MemoryNode) -> None:
        """Create a defines edge from self node to the given node."""
        now = datetime.now(timezone.utc).isoformat()

        # Insert edge into DB
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO edges (source_id, target_id, edge_type, weight, created) "
                "VALUES (?, ?, 'defines', 1.0, ?)",
                (self.user_node_id, node.id, now),
            )

        # Update the self node's markdown connections
        self_node = self.file_store.load(self.user_node_id)
        if self_node:
            self_node.connections.append(
                Connection(target=node.id, edge=EdgeType.defines, weight=1.0)
            )
            self_node.touch_updated()
            self.file_store.save(self_node)

    @_serialized_memory_operation
    def _record_confirmed_use(self, node_id: str) -> None:
        """Record confirmed use, updating stability only when it is off cooldown.

        Serialized because the cooldown is a check-then-write pair (#221,
        council round 3): the recall paths that call this are not themselves
        serialized, so two concurrent recalls would both read a stale
        last_review and both bump stability. _memory_operation_lock is an
        RLock, so the call sites that already hold it re-enter safely.

        Lock order: this decorator acquires the memory lock before the body
        opens db.transaction(), i.e. memory-lock -> db-lock. The inverse order
        (db-lock -> memory-lock, via file_store calls inside a transaction)
        exists in _seed_stability_from_access_count, _migrate_identity_tiers,
        and _ensure_self_node, but all three run only from startup() before the
        server serves, so the two orders never interleave today. Invariant this
        depends on: never call file_store inside db.transaction() outside
        startup().
        """
        node = self.file_store.load(node_id)
        if node is None:
            return
        now = datetime.now(timezone.utc)

        # One numeric stability update per node per cooldown window (#221): the
        # old formula let ten same-session touches compound to ~57x. last_accessed
        # below still advances on every call, and Task 4 repoints decay and
        # importance at it, so a node in active use never reads as stale even
        # though last_review now lags by up to one cooldown window.
        if lifecycle.reinforcement_due(
            node.last_review, now, self.settings.fsrs_reinforcement_cooldown_days
        ):
            # reinforcement cooldown can leave last_review a full window behind
            # a use that already landed inside it (PR #239 review comment):
            # last_accessed is the actual spacing signal, last_review only gates.
            anchor = node.last_accessed or node.last_review
            days_since = max((now - anchor).total_seconds() / 86400, 0.0)
            node.stability = lifecycle.reinforced_stability(
                node.stability,
                days_since,
                growth_factor=self.settings.fsrs_growth_factor,
                growth_exponent=self.settings.fsrs_growth_exponent,
                spacing_cap=self.settings.fsrs_spacing_cap,
                max_stability=self.settings.fsrs_max_stability,
                initial_stability=self.settings.fsrs_initial_stability,
            )
            node.last_review = now

        # Reversible promotion (#223, decided in #191). Deliberately AFTER the
        # cooldown block: the bounded update runs on the OLD stability first, then
        # the floor lifts the result. The floor also runs when the cooldown blocked
        # the numeric update — otherwise a second confirmed use in one day promotes
        # with S=1, buying a ~29 h lease that the next decay run immediately revokes.
        # promotion_floor is max() against a constant, so running it on every
        # promotion cannot push stability past one initial lease.
        #
        # superseded_by blocks ONLY consolidation sources. A generic derived_from
        # target promotes, which is the narrowing #191 asked for over the originally
        # proposed blanket exclusion.
        #
        # And it blocks only while the consolidation node it points at still exists:
        # a dangling marker (the replacement was deleted — the #192 scenario) would
        # otherwise bury this memory forever with nothing left standing in for it, so
        # the next confirmed use un-buries it. The marker itself is NOT cleared —
        # it is the provenance record, and only the block is lifted. The extra load
        # is cheap and rare: it runs only for an archival node that carries a marker.
        #
        # The id is compared in full, not merely tested for None: FileStore resolves
        # an id through the eight-character prefix in the filename and returns the
        # first match without re-checking what it loaded (#280), so a deleted
        # replacement whose prefix collides with an unrelated node comes back as that
        # node. `is not None` would read that as live and bury this memory forever.
        promoted = False
        if node.tier is Tier.archival:
            replacement = (
                self.file_store.load(node.superseded_by)
                if node.superseded_by is not None
                else None
            )
            superseded_by_live = (
                replacement is not None and replacement.id == node.superseded_by
            )
            if not superseded_by_live:
                node.stability = lifecycle.promotion_floor(
                    node.stability, self.settings.fsrs_initial_stability
                )
                # Goes through TierManager.promote(), not `node.tier = ...`: this gives
                # #223's root cause its first production caller and brings the tier-ordering
                # guard along. promote() calls touch_updated(), so `updated` advances — that
                # is correct, the tier genuinely changed, and `updated` feeds LWW sync; not
                # advancing it would let a stale remote copy win and silently re-archive.
                promoted = self.tier_manager.promote(node, Tier.working)

        # Standard access tracking
        node.last_accessed = now
        node.access_count += 1

        self.file_store.save(node)
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE nodes SET access_count = ?, last_accessed = ?, stability = ?, "
                "last_review = ?, tier = ?, updated = ? WHERE id = ?",
                (
                    node.access_count,
                    node.last_accessed.isoformat(),
                    node.stability,
                    node.last_review.isoformat() if node.last_review else None,
                    node.tier.value,
                    node.updated.isoformat(),
                    node_id,
                ),
            )

        if promoted:
            # After the transaction: _write_audit_log opens its own, so it cannot
            # sit inside. Same position update_node places its own audit call.
            self._write_audit_log(
                operation="promote",
                node_id=node_id,
                detail=json.dumps({"from": "archival", "to": "working"}),
            )

    @_serialized_memory_operation
    def _mark_superseded(self, source_id: str, consolidation_id: str) -> None:
        """Record that *source_id* was replaced by *consolidation_id* (#223).

        Written here rather than through update_node because superseded_by is
        deliberately absent from UpdateNodeRequest: it is policy state, and no
        agent sets it. Serialized for the same reason _record_confirmed_use is —
        this is a load-modify-save pair.

        `updated` is intentionally NOT advanced here: the consolidator's
        update_node(tier=archival) on the next line already does it, and
        touch_updated is reserved for content mutations.
        """
        node = self.file_store.load(source_id)
        if node is None:
            return
        node.superseded_by = consolidation_id
        self.file_store.save(node)
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE nodes SET superseded_by = ? WHERE id = ?",
                (consolidation_id, source_id),
            )

    # --- Private helpers ---

    def _supplement_temporal(
        self,
        results: list[dict],
        limit: int,
        created_after: str,
        created_before: str | None,
        filters: dict,
        default_space: str | None = None,
    ) -> list[dict]:
        """Supplement results with SQL-based recent nodes when temporal filters are active.

        Fetches nodes directly by ``created`` column, deduplicates against
        existing results, applies type/tier/space filters, and appends to
        the result list up to *limit*.

        Supplements are ordered by (space priority, recency) so temporal
        recall honours the same current/global/other-space prioritization
        applied to semantic results (see ``_apply_space_scores``): a newer
        other-project node cannot outrank an older current-project one. The
        base score stays a low placeholder (exempt from the relevance floor)
        — this is prioritization, not scoring — and each result carries a
        ``_space_factor`` so downstream re-sorts (e.g. whisper's temporal
        recency sort) keep the same space priority.
        """
        existing_ids = {r["node"]["id"] for r in results}
        needed = limit - len(results)
        # Fetch more than needed to account for filter losses
        recent = self.graph.get_recent_nodes(
            limit=needed * 3,
            after=created_after,
            before=created_before,
        )

        types_filter = filters.get("types")
        tiers_filter = filters.get("tiers")
        spaces_filter = filters.get("spaces")

        boost_global = self.settings.space_boost_global
        boost_other = self.settings.space_boost_other

        candidates: list[tuple[float, dict]] = []
        for node in recent:
            if node["id"] in existing_ids:
                continue
            if types_filter and node["type"] not in types_filter:
                continue
            if tiers_filter and node["tier"] not in tiers_filter:
                continue
            if spaces_filter and node.get("space") not in spaces_filter:
                continue
            space = node.get("space")
            if not default_space or space == default_space:
                factor = 1.0
            elif space is None:
                factor = boost_global
            else:
                factor = boost_other
            candidates.append((factor, node))

        # Space priority first, recency second: an older current-space node
        # outranks a newer other-space one.
        candidates.sort(
            key=lambda c: (c[0], c[1].get("created") or ""), reverse=True
        )

        for factor, node in candidates[:needed]:
            # Low base score so these don't outrank relevance-matched results
            # and stay exempt from the relevance floor; _space_factor carries
            # the space prioritization into any downstream re-sort.
            results.append({
                "node": node, "score": 0.001, "source": "temporal",
                "_space_factor": factor,
            })

        return results

    def _apply_space_scores(
        self, results: list[dict], default_space: str
    ) -> list[dict]:
        """Apply multiplicative space factors to search scores and re-sort.

        Current project: 1.0x (no penalty)
        Global (space=None): space_boost_global (default 0.85x)
        Other project: space_boost_other (default 0.6x)
        """
        boost_global = self.settings.space_boost_global
        boost_other = self.settings.space_boost_other

        for r in results:
            node = r["node"] if "node" in r else r
            space = node.get("space")
            if space == default_space:
                factor = 1.0
            elif space is None:
                factor = boost_global
            else:
                factor = boost_other
            # Record the factor so the whisper injection gate can re-apply
            # cross-space demotion to the absolute gate signal (which, unlike
            # the blended score mutated here, carries no space penalty).
            r["_space_factor"] = factor
            r["score"] = r.get("score", 0.0) * factor

        results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        return results

    def _spread_activation(self, results: list[dict], limit: int) -> list[dict]:
        """Enrich search results with graph neighbors via spreading activation.

        Takes the top seed_count results as seeds, traverses their depth-1 edges,
        scores neighbors, deduplicates against direct hits, and merges activated
        neighbors into the result list sorted by score — so a highly-connected
        neighbor can outrank a low-relevance direct hit.

        Results activated via ``contradicts`` edges are labelled with
        ``source="conflict"`` so the formatter can present them distinctly.
        """
        if not results:
            return results

        seed_count = self.settings.activation_seed_count
        max_per_seed = self.settings.activation_max_per_seed
        decay = self.settings.activation_decay

        seeds = results[:seed_count]
        direct_ids = {r["node"]["id"] if "node" in r else r["id"] for r in results}

        # neighbor_id -> (activation_score, seed_id, edge_type)
        activated: dict[str, tuple[float, str, str]] = {}

        for seed in seeds:
            seed_node = seed["node"] if "node" in seed else seed
            seed_id = seed_node["id"]
            _s = seed.get("score")
            seed_score = _s if _s is not None else 1.0

            edges = self.graph.get_edges_for(seed_id)

            # Score all neighbors for this seed
            candidates: list[tuple[str, float, str]] = []  # (neighbor_id, score, edge_type)
            for edge in edges:
                neighbor_id = (
                    edge["target_id"] if edge["source_id"] == seed_id else edge["source_id"]
                )
                if neighbor_id in direct_ids:
                    continue

                edge_type = edge["edge_type"]
                _w = edge.get("weight")
                edge_weight = _w if _w is not None else 0.5
                type_factor = _EDGE_TYPE_FACTORS.get(edge_type, 0.5)
                score = seed_score * edge_weight * type_factor * decay
                candidates.append((neighbor_id, score, edge_type))

            # Sort by score descending, cap per seed
            candidates.sort(key=lambda x: x[1], reverse=True)
            for neighbor_id, score, edge_type in candidates[:max_per_seed]:
                existing = activated.get(neighbor_id)
                if existing is None or score > existing[0]:
                    activated[neighbor_id] = (score, seed_id, edge_type)

        # Build activated result entries (batch-fetch all nodes at once)
        activated_node_map = self.graph.get_nodes_batch(list(activated.keys()))
        activated_results = []
        for neighbor_id, (score, seed_id, edge_type) in activated.items():
            node = activated_node_map.get(neighbor_id)
            if node is None:
                continue
            source = "conflict" if edge_type == "contradicts" else "activated"
            activated_results.append({
                "node": node,
                "score": score,
                "source": source,
                "activated_by": seed_id,
                "activation_edge": edge_type,
            })

        # Merge direct + activated results, sort by score descending
        merged = results + activated_results
        merged.sort(key=lambda x: (x.get("score") or 0), reverse=True)

        return merged[:limit]

    def _get_hybrid_search(self):
        # Double-checked locking: recall now runs in the Starlette threadpool (#19),
        # so a lock-free check-then-set let concurrent first-hits each construct a
        # HybridSearch (#27). The fast path stays lock-free once warmed.
        if self._hybrid_search is not None:
            return self._hybrid_search
        with self._hybrid_search_lock:
            if self._hybrid_search is not None:
                return self._hybrid_search
            try:
                from ormah.embeddings.hybrid_search import HybridSearch

                self._hybrid_search = HybridSearch(self.db, self.settings)
                return self._hybrid_search
            except ImportError:
                return None

    def _index_embedding(self, node: MemoryNode) -> None:
        try:
            from ormah.embeddings.vector_store import VectorStore
            from ormah.embeddings.encoder import get_encoder

            encoder = get_encoder(self.settings)
            vec_store = VectorStore(self.db)
            text = _embedding_text(node.title, node.content, self.settings.embedding_max_content_chars)
            embedding = encoder.encode(text)
            vec_store.upsert(node.id, embedding)
        except Exception as e:
            logger.warning("Failed to index embedding for node %s: %s", node.id[:8], e)

    def _auto_link_node(self, node: MemoryNode) -> list[tuple[str, str, float]]:
        """Find similar existing nodes and create edges. Returns [(id, title, similarity)]."""
        try:
            from ormah.embeddings.vector_store import VectorStore
            from ormah.embeddings.encoder import get_encoder

            encoder = get_encoder(self.settings)
            vec_store = VectorStore(self.db)

            text = _embedding_text(node.title, node.content, self.settings.embedding_max_content_chars)
            if not text:
                return []

            query_vec = encoder.encode(text)
            similar = vec_store.search(query_vec, limit=6)

            threshold = self.settings.auto_link_similarity_threshold
            cross_space_penalty = self.settings.auto_link_cross_space_penalty
            links = []

            for match in similar:
                if match["id"] == node.id:
                    continue

                similarity = match["similarity"]

                # Penalize cross-space pairs
                other = self.graph.get_node(match["id"])
                if other is not None:
                    src_space = node.space or ""
                    tgt_space = other.get("space") or ""
                    if src_space != tgt_space:
                        similarity -= cross_space_penalty

                if similarity < threshold:
                    continue

                # Check edge doesn't already exist
                existing = self.db.conn.execute(
                    "SELECT 1 FROM edges WHERE "
                    "(source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)",
                    (node.id, match["id"], match["id"], node.id),
                ).fetchone()
                if existing:
                    continue

                other = self.graph.get_node(match["id"])
                title = (other.get("title") or other.get("content", "")[:50]) if other else match["id"]
                links.append((match["id"], title, similarity))

            if links:
                with self.db.transaction() as conn:
                    for match_id, title, similarity in links:
                        conn.execute(
                            "INSERT INTO edges (source_id, target_id, edge_type, weight, created) "
                            "VALUES (?, ?, 'related_to', ?, ?)",
                            (node.id, match_id, round(similarity, 3),
                             datetime.now(timezone.utc).isoformat()),
                        )

                        # Also update the markdown file
                        from ormah.models.node import Connection, EdgeType
                        node.connections.append(
                            Connection(target=match_id, edge=EdgeType.related_to,
                                       weight=round(similarity, 2))
                        )
                node.touch_updated()
                self.file_store.save(node)  # persist auto-linked connections

            return links

        except Exception as e:
            logger.debug("Auto-link on remember failed: %s", e)
            return []

    # --- Provenance ---

    @staticmethod
    def get_file_provenance(watch_dir: str, rel_path: str) -> list[str]:
        """Return node_ids associated with a file via hippocampus state.

        Reads the hippocampus state file for *watch_dir* and returns the
        ``node_ids`` list stored for *rel_path*.  Returns an empty list if
        the state file doesn't exist or the file has no entry.
        """
        from ormah.background.hippocampus import _load_state

        state = _load_state(Path(watch_dir))
        entry = state.get(rel_path)
        if entry is None:
            return []
        return entry.get("node_ids", [])

    # --- Conversation ingestion ---

    @_serialized_memory_operation
    def ingest_conversation(
        self,
        content: str,
        space: str | None = None,
        agent_id: str | None = None,
        dry_run: bool = False,
        extra_tags: list[str] | None = None,
    ) -> list[dict] | str:
        """Extract and store memories from raw conversation text.

        Uses the configured LLM to identify memorable information,
        deduplicates against existing memories, and creates nodes.

        When *dry_run* is True, runs extraction and dedup but skips storage.
        Returns list of dicts with extracted/created memory info,
        or an error string if the LLM is unavailable.
        """
        if len(content.strip()) < 50:
            return []

        extracted = self._extract_memories_llm(content)
        if isinstance(extracted, str):
            return extracted  # error message

        if not extracted:
            return []

        created = []
        skipped = 0
        for mem in extracted:
            if not isinstance(mem, dict):
                continue
            mem_content = mem.get("content", "").strip()
            if not mem_content:
                continue

            # Dedup: check if a very similar memory already exists (skip in dry_run)
            if not dry_run and self._is_duplicate_memory(mem_content):
                logger.debug("Skipping duplicate: %s", mem.get("title", mem_content[:40]))
                skipped += 1
                continue

            try:
                node_type = NodeType(mem.get("type", "fact"))
            except ValueError:
                node_type = NodeType.fact

            mem_title = mem.get("title") or _generate_title(mem_content)

            # Default confidence for auto-ingested memories: 0.7
            confidence = mem.get("confidence", 0.7)

            tags = mem.get("tags", []) + ["auto-ingested"] + (extra_tags or [])

            # The Extractor may send the label as a tag, and the flag as a string such
            # as "false".
            about_self = node_type in SELF_LABEL_TYPES and (
                str(mem.get("about_self")).lower() == "true" or "about_self" in tags
            )
            tags = [t for t in tags if t != "about_self"]
            if about_self:
                tags.append("about_self")

            if dry_run:
                created.append({
                    "title": mem_title,
                    "content": mem_content,
                    "type": node_type.value,
                    "tags": tags,
                    "about_self": about_self,
                    "confidence": confidence,
                })
                continue

            req = CreateNodeRequest(
                content=mem_content,
                type=node_type,
                title=mem_title,
                tags=tags,
                space=space,
                about_self=about_self,
                confidence=confidence,
            )
            node_id, _ = self.remember(req, agent_id=agent_id or "ingester")
            created.append({
                "node_id": node_id,
                "title": mem_title,
            })

        if skipped:
            logger.debug("Ingestion: skipped %d duplicates", skipped)
        if created and not dry_run:
            logger.info("Ingested %d memories from conversation", len(created))
        return created

    def _extract_memories_llm(self, content: str) -> list[dict] | str:
        """Use configured LLM to extract memories from conversation text.

        Returns a list of memory dicts on success, or an error string
        if the LLM is unavailable.
        """
        try:
            from ormah.background.llm_client import llm_generate

            max_chars = self.settings.ingest_max_content_chars
            prompt = _INGEST_LLM_PROMPT.format(conversation=content[:max_chars])
            raw = llm_generate(self.settings, prompt, json_mode=True)
            if raw is None:
                return (
                    "No LLM available for server-side extraction. "
                    "Pass pre-extracted memories via the 'memories' parameter instead."
                )

            # Extract JSON from response — handle markdown fences and surrounding prose
            stripped = _extract_json(raw)
            logger.debug("LLM raw (%d chars), extracted JSON (%d chars): %.300s",
                         len(raw), len(stripped), stripped)
            result = json.loads(stripped)
            # Unwrap: support {"memories": [...]}, {"memories": {"memories": [...]}}, or bare list
            memories = result
            while isinstance(memories, dict) and "memories" in memories:
                memories = memories["memories"]
            if isinstance(memories, list):
                return memories
            return []
        except Exception as e:
            logger.warning("LLM extraction failed: %s", e)
            return (
                "LLM extraction failed. "
                "Pass pre-extracted memories via the 'memories' parameter instead."
            )

    def _canonical_feedback_reference(
        self, node_id: str, whisper_log_id: int | None
    ) -> tuple[str, str | None]:
        """Apply the node-reference rules to feedback. Returns (reference, refusal).

        Feedback reinforces a memory, so its reference follows the same rules as every
        other entry point: at least 8 characters, no pattern syntax, and never a guess
        between two memories. This runs before the feedback transaction opens because
        the resolver reads the file store, and taking the store's lock inside a
        database transaction would invert the order every writer uses.

        With a *whisper_log_id* the event itself names the memory, so the reference
        only has to be that id or a prefix of it at least 8 characters long; that check
        stays where the event is loaded. Without one, a prefix that names exactly one live memory is replaced by
        its Full id, so `whisper_log` is then matched exactly and feedback can never
        land on a different memory that merely shares the prefix. A prefix no live
        memory has is passed through for the legacy `whisper_log` lookup.
        """
        if not isinstance(node_id, str):
            return "", "The node reference must be a string. No feedback was recorded."
        reference = node_id.strip().lower()
        if not reference:
            return "", "The node reference is empty. No feedback was recorded."
        if whisper_log_id is None and len(reference) < SHORT_ID_LENGTH:
            return reference, (
                f"Node reference {reference} is too short to name one memory: "
                "use its Full id. No feedback was recorded."
            )
        if any(ch in PATTERN_CHARACTERS for ch in reference):
            return reference, f"No whisper_log entry found for node {reference}"
        if whisper_log_id is None and len(reference) < FULL_ID_LENGTH:
            resolution = self.resolve_node_reference(reference)
            if resolution.problem is not None:
                return reference, f"{resolution.problem} No feedback was recorded."
            if resolution.full_id is not None:
                reference = resolution.full_id
        return reference, None

    def _resolve_feedback_node_id(self, node_id: str) -> tuple[str | None, str | None]:
        """Resolve a feedback node ID against whisper_log.

        Whisper output exposes short 8-character IDs, but whisper_log stores
        full UUIDs. Accept an exact match first, then fall back to a unique
        prefix match so feedback works with whispered IDs.
        """
        exact = self.db.conn.execute(
            """
            SELECT node_id
            FROM whisper_log
            WHERE node_id = ?
            ORDER BY logged_at DESC, id DESC
            LIMIT 1
            """,
            (node_id,),
        ).fetchone()
        if exact is not None:
            return exact["node_id"], None

        if len(node_id) >= 36:
            return None, f"No whisper_log entry found for node {node_id}"

        matches = self.db.conn.execute(
            """
            SELECT node_id, MAX(logged_at) AS last_logged_at
            FROM whisper_log
            WHERE node_id LIKE ?
            GROUP BY node_id
            ORDER BY last_logged_at DESC
            LIMIT 2
            """,
            (node_id + "%",),
        ).fetchall()
        if not matches:
            return None, f"No whisper_log entry found for node {node_id}"
        if len(matches) > 1:
            matched = ", ".join(row["node_id"] for row in matches)
            return None, f"Ambiguous node ID prefix {node_id}; matched {matched}"
        return matches[0]["node_id"], None

    def _load_feedback_whisper_log_row(
        self,
        node_id: str,
        whisper_log_id: int | None,
    ) -> tuple[str | None, Any | None, str | None]:
        if whisper_log_id is not None:
            row = self.db.conn.execute(
                """
                SELECT
                    wl.id, wl.node_id,
                    COALESCE(re.prompt_vec, wl.prompt_vec) AS prompt_vec,
                    COALESCE(re.prompt_text, wl.prompt_text) AS prompt_text,
                    COALESCE(re.prompt_hash, wl.prompt_hash) AS prompt_hash,
                    COALESCE(re.session_id, wl.session_id) AS session_id,
                    COALESCE(re.space, wl.space) AS space
                FROM whisper_log wl
                LEFT JOIN retrieval_events re ON re.id = wl.retrieval_event_id
                WHERE wl.id = ?
                """,
                (whisper_log_id,),
            ).fetchone()
            if row is None:
                return None, None, f"No whisper_log entry found for whisper_log_id {whisper_log_id}"
            resolved_node_id = row["node_id"]
            # The event names the memory; the reference has to be that id or a prefix
            # of it long enough to be an alias.
            if not node_id or (
                node_id != resolved_node_id
                and not (
                    len(node_id) >= SHORT_ID_LENGTH
                    and resolved_node_id.startswith(node_id)
                )
            ):
                return (
                    None,
                    None,
                    f"whisper_log_id {whisper_log_id} belongs to node "
                    f"{resolved_node_id}, not {node_id}",
                )
            return resolved_node_id, row, None

        resolved_node_id, error = self._resolve_feedback_node_id(node_id)
        if error is not None:
            return None, None, error
        if resolved_node_id != node_id:
            # Matched by prefix. whisper_log only knows the memories that were surfaced,
            # so a prefix unique there can still be shared by a memory that was not —
            # and the agent may mean that one. Feedback reinforces, so it waits for an
            # alias that names one memory.
            try:
                self.graph.resolve_node(node_id)
            except UnresolvedNodeReference as exc:
                return None, None, f"{exc} No feedback was recorded."

        row = self.db.conn.execute(
            """
            SELECT
                wl.id, wl.node_id,
                COALESCE(re.prompt_vec, wl.prompt_vec) AS prompt_vec,
                COALESCE(re.prompt_text, wl.prompt_text) AS prompt_text,
                COALESCE(re.prompt_hash, wl.prompt_hash) AS prompt_hash,
                COALESCE(re.session_id, wl.session_id) AS session_id,
                COALESCE(re.space, wl.space) AS space
            FROM whisper_log wl
            LEFT JOIN retrieval_events re ON re.id = wl.retrieval_event_id
            WHERE wl.node_id = ?
            ORDER BY wl.logged_at DESC, wl.id DESC
            LIMIT 1
            """,
            (resolved_node_id,),
        ).fetchone()

        if row is None:
            return None, None, f"No whisper_log entry found for node {node_id}"
        return resolved_node_id, row, None

    def _claim_confirmed_use(
        self,
        conn,
        whisper_log_id: int | None,
        node_id: str,
        *,
        signal: int,
        source: str,
    ) -> bool:
        """Take the at-most-once confirmed-use claim for one (event, node) pair.

        Returns True only for the caller that actually inserts the claim, so a
        whisper event reinforces at most once no matter how many qualified
        positives arrive, from how many sources, in what order.

        The claim is a durable monotonic latch, deliberately independent of
        affinity and signals. affinity is mutable — explicit feedback UPDATEs the
        single row per (node_id, whisper_log_id) — so deriving confirmation from
        it makes a +1/-1/+1 cycle confirm twice, and makes a pre-existing
        auto_heuristic row swallow a later qualified positive. The signals unique
        key omits polarity and is never updated, so deriving it from there makes
        -1 followed by +1 never confirm at all.

        Fail-closed: an unqualified signal, a source outside the allowlist, a
        missing whisper_log_id, or an event that was never injected claims
        nothing. was_injected = 1 is the provenance test: only a memory the
        agent actually saw can have been used. Historical held-back events have
        was_injected = 0, so feedback on them can be relevance evidence but is
        never use. The other two callers already satisfy this —
        _log_feedback_candidates hardcodes was_injected = 1 and the session
        watcher filters on it — so the condition costs them nothing.

        Enforced in SQL rather than by the caller so a future fourth caller
        cannot reopen the hole. changes() returns 0 both for a non-injected
        event and for an already-taken claim; both mean "do not reinforce".

        MUST be called inside the caller's transaction. Claiming after the
        mutator instead would let two concurrent confirmations both pass and
        both reinforce; @_serialized_memory_operation keeps the read-modify-write
        correct but cannot enforce once-per-event.
        """
        if whisper_log_id is None or signal != 1 or source not in _CONFIRMED_USE_SOURCES:
            return False
        conn.execute(
            """
            INSERT INTO confirmed_use_claims (whisper_log_id, node_id, claimed_at)
            SELECT wl.id, ?, datetime('now')
            FROM whisper_log wl
            WHERE wl.id = ? AND wl.was_injected = 1
            ON CONFLICT DO NOTHING
            """,
            (node_id, whisper_log_id),
        )
        return conn.execute("SELECT changes()").fetchone()[0] == 1

    def submit_feedback(
        self,
        node_id: str,
        signal: int,
        source: str = "explicit",
        whisper_log_id: int | None = None,
    ) -> str:
        """Record feedback while preventing retention from deleting its event."""
        node_id, refusal = self._canonical_feedback_reference(node_id, whisper_log_id)
        if refusal is not None:
            return refusal
        with self.db.transaction():
            resolved_node_id, became_confirmed, message = self._submit_feedback_locked(
                node_id=node_id,
                signal=signal,
                source=source,
                whisper_log_id=whisper_log_id,
            )
        # Reinforcement runs after the transaction commits: db.transaction() holds a
        # process-level lock for its whole body, and _record_confirmed_use does file
        # I/O. Calling it inside would also take db_lock before memory_lock, inverting
        # the order every serialized writer uses.
        #
        # Isolated, and never propagated. The affinity and signals rows are already
        # durably committed and the route returns this value straight to the caller,
        # so raising here would report a failure for evidence that was recorded. The
        # contract is at-most-once: the claim stays taken and
        # this reinforcement is simply lost, as a logged miss.
        if became_confirmed:
            try:
                self._record_confirmed_use(resolved_node_id)
            except Exception:
                logger.exception(
                    "confirmed-use reinforcement failed for node %s", resolved_node_id
                )
        return message

    def _submit_feedback_locked(
        self,
        node_id: str,
        signal: int,
        source: str = "explicit",
        whisper_log_id: int | None = None,
    ) -> tuple[str | None, bool, str]:
        """Record explicit or implicit feedback signal for a whisper candidate.

        When *whisper_log_id* is supplied, feedback attaches to that exact
        whisper/recall event after verifying the event belongs to *node_id*.
        Without it, Ormah keeps the legacy compatibility fallback of using the
        most recent whisper_log row for the resolved node ID. That fallback is
        not exact and callers should pass whisper_log_id whenever it is shown.
        """
        resolved_node_id, row, error = self._load_feedback_whisper_log_row(
            node_id, whisper_log_id,
        )
        if error is not None:
            return None, False, error
        assert resolved_node_id is not None
        assert row is not None

        prompt_vec = row["prompt_vec"]
        prompt_text = row["prompt_text"]
        prompt_hash = row["prompt_hash"]
        session_id = row["session_id"]
        space = row["space"]
        whisper_log_id = row["id"]

        with self.db.transaction() as conn:
            became_confirmed = self._claim_confirmed_use(
                conn,
                whisper_log_id,
                resolved_node_id,
                signal=signal,
                source=source,
            )
            conn.execute(
                """
                INSERT INTO affinity
                    (
                        prompt_vec, prompt_text, node_id, signal, source,
                        confirmed_at, space, session_id, whisper_log_id
                    )
                VALUES (?, ?, ?, ?, ?, datetime('now'), ?, ?, ?)
                ON CONFLICT DO NOTHING
                """,
                (
                    prompt_vec,
                    prompt_text,
                    resolved_node_id,
                    signal,
                    source,
                    space,
                    session_id,
                    whisper_log_id,
                ),
            )
            if source == "explicit":
                conn.execute(
                    """
                    UPDATE affinity
                    SET signal = ?, source = ?, confirmed_at = datetime('now')
                    WHERE node_id = ? AND whisper_log_id = ?
                    """,
                    (signal, source, resolved_node_id, whisper_log_id),
                )
            conn.execute(
                """
                INSERT INTO signals
                    (
                        whisper_log_id, node_id, signal_type, polarity, strength,
                        source, session_id, surface, space, prompt_hash, evidence, created
                    )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT DO NOTHING
                """,
                (
                    whisper_log_id,
                    resolved_node_id,
                    "feedback_submitted",
                    signal,
                    1.0,
                    source,
                    session_id,
                    "submit_feedback",
                    space,
                    prompt_hash,
                    json.dumps({"source": source}),
                ),
            )
            if source != "implicit":
                conn.execute(
                    """
                    UPDATE review_log SET answered = 1
                    WHERE id = (
                        SELECT id FROM review_log
                        WHERE node_id = ? AND answered = 0
                        ORDER BY surfaced_at DESC LIMIT 1
                    )
                    """,
                    (resolved_node_id,),
                )

        return (
            resolved_node_id,
            became_confirmed,
            f"Feedback recorded for node {resolved_node_id}",
        )

    def _is_duplicate_memory(self, content: str) -> bool:
        """Check if a very similar memory already exists using vector search."""
        try:
            from ormah.embeddings.encoder import get_encoder
            from ormah.embeddings.vector_store import VectorStore

            encoder = get_encoder(self.settings)
            vec_store = VectorStore(self.db)

            query_vec = encoder.encode(content)
            results = vec_store.search(query_vec, limit=1)

            if results and results[0]["similarity"] >= self.settings.auto_merge_threshold:
                return True
        except Exception as e:
            logger.debug("Dedup check failed: %s", e)

        return False


_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def _extract_json(raw: str) -> str:
    """Extract JSON from an LLM response that may contain markdown fences or prose."""
    # Try direct parse first
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        return stripped

    # Look for ```json ... ``` fenced block
    m = _FENCE_RE.search(raw)
    if m:
        return m.group(1).strip()

    # Last resort: find first { or [ to last matching } or ]
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = raw.find(start_char)
        end = raw.rfind(end_char)
        if start != -1 and end > start:
            return raw[start : end + 1]

    return stripped


_INGEST_LLM_PROMPT = """\
You are a memory curator for a persistent knowledge graph. Your job: read a conversation and extract memories that will be valuable in future sessions — days or weeks later, when all context is gone.

These memories are stored as typed nodes in a graph with semantic search. They will be retrieved by an AI assistant to provide context it wouldn't otherwise have. Every memory you extract should pass this test: "Would an AI assistant benefit from knowing this when helping the user on a related task in the future?"

## Quality bar

A good memory is **specific, self-contained, and searchable**. It must:
1. Be understood in complete isolation — no "this", "the above", "as discussed"
2. Include concrete details — names, versions, paths, specific choices, numbers
3. Have a title that distinguishes it from related memories (titles are weighted 10x in search)

BAD: "The project uses SQLite for storage"
GOOD: "Chose SQLite over PostgreSQL for ormah's index because the system is local-first and single-user. The DB stores FTS5 indexes, vector embeddings (via sqlite-vec), and node metadata. File-based markdown is the source of truth; SQLite is a derived index."

BAD: "User prefers dark mode"
GOOD: "User prefers dark mode in all editors and terminals. Specifically mentioned VS Code, iTerm2, and Obsidian."

BAD: "Discussed authentication approach"
GOOD: "Decided to use JWT tokens over session cookies for the API because the client is a CLI tool, not a browser. Tokens are stored in ~/.config/app/auth.json with 7-day expiry."

## What to extract (priority order)

1. **Decisions with reasoning** (type: "decision") — The most valuable memory type. What was chosen, what was rejected, and WHY. The reasoning prevents re-litigating the same decision in future sessions. Always name the alternatives.

2. **User corrections and "no" moments** (type: "preference" or "decision") — When the user pushed back, said "no", or corrected the AI. These reveal unstated preferences.

3. **Preferences and opinions** (type: "preference") — Must be specific. "Prefers map/filter over for loops, avoids classes unless modeling state" not "prefers functional style".

4. **Architecture and design patterns** (type: "fact" or "concept") — HOW the system works, not just what it does. Include the constraints that shaped the design. Name specific files, modules, patterns.

5. **Procedures discovered through effort** (type: "procedure") — Steps that weren't obvious. Include the exact commands, flags, paths. These save future sessions from re-discovering the same process.

6. **Goals and strategic direction** (type: "goal") — What the user is trying to achieve long-term. Include context on why this goal matters to them.

7. **Surprising findings** (type: "observation") — Bugs with non-obvious causes, unexpected library behavior, performance discoveries. These are high-value because they prevent repeat mistakes.

8. **Personal identity facts** (type: "person" or "fact") — Name, role, email, location, team.

## What NOT to extract

- Vague summaries that could apply to any project
- Generic technical knowledge the AI already has
- Intermediate debugging steps that led nowhere
- Routine code changes with no decision or learning behind them
- Information already captured more specifically by another memory in your output
- The same fact restated at different granularities — pick the most specific version
- **Code read-throughs where the user is just tracing existing logic** — if the user reads code and the AI confirms what it says, this information is already in the codebase. Only extract things that go BEYOND what's already in the code: decisions, preferences, surprises, corrections. "I traced through the pipeline and it works as expected" is NOT worth storing.

## Deduplication within your output

Before adding a memory to your list, check if you've already extracted something that covers the same ground. Prefer fewer, richer memories over many thin ones. If a decision memory already explains the architecture, you don't need a separate architecture fact.

## Output format

For each memory:
- "content": 2-5 sentences. Be specific — include names, versions, paths, flags. For decisions, always state what was rejected and why. Write as if explaining to a knowledgeable colleague who has no context about this conversation.
- "type": One of: fact, decision, preference, event, person, project, concept, procedure, goal, observation. Choose carefully — type affects how the memory is weighted, stored, and retrieved.
- "title": 5-12 words. Must be specific enough to distinguish this memory from related ones. The title is heavily weighted in search — make it count. BAD: "Database choice". GOOD: "Chose SQLite over Postgres for local-first single-user index".
- "tags": 2-5 tags. Include the project name if mentioned, technology names, and domain terms. Tags are indexed for search.
- "about_self": true only when "type" is "person" or "preference" and the memory is about the user: who they are, or what they prefer. False for every other type, even when the user said it or did it. This triggers special handling: person types get promoted to core memory; user-related memories are marked for recall and whisper.
- "confidence": 0.0-1.0. Use 1.0 for explicit statements by the user. Use 0.7-0.9 for clear but unstated implications. Use 0.4-0.6 for inferences you're less sure about. Low confidence memories are penalized in search ranking, so be honest.

Return: {{"memories": [...]}}
Return {{"memories": []}} if nothing worth remembering was discussed.

## Conversation

{conversation}
"""
