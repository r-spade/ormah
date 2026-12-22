# Background Jobs

Verified against the current repository state on 2026-04-07.

Ormah uses APScheduler to run maintenance tasks that keep the derived graph and ranking state healthy over time.

## Scheduler

**Code**: `src/ormah/background/scheduler.py`

The scheduler is a `BackgroundScheduler` with a `120` second misfire grace window.

Registered jobs:

| Job | Default interval | LLM required? | Purpose |
|---|---:|:---:|---|
| `auto_linker` | 24h | yes | classify and create semantic edges |
| `decay_manager` | 24h | no | demote stale working memories |
| `conflict_detector` | 24h | yes | detect contradictions / evolutions |
| `duplicate_merger` | 24h | yes | detect near-duplicates |
| `auto_cluster` | 60m | no | assign spaces to unassigned nodes |
| `consolidator` | 24h | yes | synthesize working-memory clusters |
| `importance_scorer` | 120m | no | recompute importance |
| `index_updater` | 1m | no | incremental derived-index sync |

## Sleep-Cycle Order

When `/admin/tasks/run-all` is used, tasks run in this order:

```text
importance_scorer
-> index_updater
-> duplicate_merger
-> conflict_detector
-> auto_linker
-> auto_cluster
-> consolidator
-> decay_manager
```

## Auto-Linker

Auto-linker finds candidate pairs through embeddings, applies a cross-space penalty, and asks the LLM to classify the relationship.

Possible outcomes include:

- `supports`
- `part_of`
- `depends_on`
- `contradicts`
- `related_to`
- `none`

## Conflict Detector

**Code**: `src/ormah/background/conflict_detector.py`

The conflict detector:

1. samples belief-like nodes
2. finds semantically similar pairs
3. asks the LLM whether they truly conflict
4. distinguishes:
   - **evolution**: newer view supersedes older one
   - **tension**: simultaneous incompatible beliefs

Important correction:

- both `evolved_from` and `contradicts` edges are currently written with `weight=0.9`

The older `0.4` figure some docs mentioned belongs to spreading activation during search, not stored conflict edges.

## Duplicate Merger

Duplicate detection uses a composite score built from:

- embedding similarity
- title similarity
- token overlap

### Merge semantics

`MemoryEngine.execute_merge()` does **not** create a brand-new merged node.

Instead it:

1. chooses a keeper node
2. optionally overwrites the keeper's title/content with merged content
3. snapshots the removed node for undo
4. remaps edges from removed -> kept
5. soft-deletes the removed markdown node
6. records merge history

In other words, duplicate merging keeps one existing node, updates it if needed, and removes the other; it does not create a separate canonical merged node.

## Consolidator

Consolidator is different from duplicate merge.

It:

1. finds clusters of **working-tier** nodes similar to one seed node; a node that does not fit the prompt budget is left out and stays working, never truncated
2. asks the LLM to synthesize a richer summary
3. creates a **new** consolidated node
4. links originals using `derived_from`
5. demotes originals to `archival`

So:

- duplicate merge -> keep one existing node
- consolidation -> create a new synthesized node

## Auto-Cluster

Auto-cluster is a simple heuristic job:

- looks for nodes with no space
- checks the spaces of connected neighbors
- uses majority vote
- writes that chosen space back to markdown and SQLite

It does not do embedding clustering or hierarchical clustering despite the name.

## Importance and Decay

- `importance_scorer` computes a normalized multi-signal importance value
- `decay_manager` uses FSRS-style retrievability alone to decide whether to demote working memories, anchored on `last_accessed` (the last confirmed use) rather than on `last_review` (the last numeric stability update), which the reinforcement cooldown can leave a window behind

Importance does not protect a node from decay. Cumulative signals such as access
and edge counts could otherwise push a stale node permanently above any threshold.
Archival is reversible dormancy, not deletion — a demoted node stays reachable by
deliberate recall. Use the `core` tier for permanent whisper eligibility. Importance
still decides which nodes survive when `core` is over its cap — see
[01 - Data Model](<./01 - Data Model.md>) for how `enforce_core_cap()` uses it.

### Importance Scorer

`importance_scorer` recomputes node importance from three dynamic signals:

1. **Access signal**: how often the node's use has been *confirmed*, based on `access_count`
2. **Edge signal**: how connected the node is in the graph, based on total edge count
3. **Recency signal**: how recently the node was touched, using half-life decay `exp(-ln(2) * days_ago / importance_recency_half_life_days)` — independent of FSRS stability

With the default configuration, those signals are weighted almost evenly:

- access weight: `0.34`
- edge weight: `0.33`
- recency weight: `0.33`

Access and edge counts are log-normalized against reference values, then the weighted score is normalized into the `0.0-1.0` range. By default:

- access reference: `50`
- edge reference: `20`

The scorer runs every `120` minutes by default and only writes a new value when the change is meaningful.

This score is not static. **Confirmed use** updates `access_count` and `last_accessed` on every event, while `stability` and `last_review` move at most once per `fsrs_reinforcement_cooldown_days`, so a memory's importance changes over time as it is used, connected, or left untouched. Merely being surfaced does not: search results, UI search, whisper injection, and graph expansion write no lifecycle fields (issue #220). Confirmed use is a deliberate `recall_node`, or qualified positive feedback — `explicit`, `implicit`, or `auto_llm_judge`. Because `access_count` now counts confirmations rather than appearances, its values are far smaller than before, and `importance_access_reference` is calibrated against the old scale.

## Walkthrough Example

Imagine two memories:

- `Chose SQLite for Ormah`
- `We switched Ormah to Postgres`

Conflict detector flow:

1. finds them as a semantically similar pair
2. LLM judges whether they are really about the same subject
3. if the newer one supersedes the older one, it writes `evolved_from`
4. the stored edge weight is `0.9`

Now compare duplicate merge:

- `Chose SQLite for Ormah`
- `Ormah uses SQLite`

If judged duplicate:

1. a keeper node is chosen
2. its content may be rewritten to include the best wording from both
3. the other node is removed and edges are remapped

## Code Anchors

- `src/ormah/background/scheduler.py`
- `src/ormah/background/auto_linker.py`
- `src/ormah/background/conflict_detector.py`
- `src/ormah/background/duplicate_merger.py`
- `src/ormah/background/consolidator.py`
- `src/ormah/background/auto_cluster.py`
- `src/ormah/background/importance_scorer.py`
- `src/ormah/background/decay_manager.py`
