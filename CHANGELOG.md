# Changelog

## [0.6.0] - 2026-07-31

### Semantic retrieval — Cortex now competes on the axis the field actually uses

Retention was won near-tautologically (Cortex implements decay, competitors do not).
Retrieval is what memory layers are bought for, and Cortex was losing badly: **0.39 against
mem0's 0.82** on a suite where two of four dimensions deliberately favour dense vector search.
It now scores **0.86**. See `docs/RETRIEVAL_BENCHMARK.md`.

The distinguishing result is the shape, not the mean: Cortex reaches **recall@k = 1.00 on all
four dimensions**, while mem0 cannot retrieve 3 of 5 multi-hop answers at all — query and
answer share no text, so nearest-neighbour search has nothing to match. mem0 still ranks
better where it can find things (perfect MRR on three dimensions).

- **WordPiece tokenization** in `brain-inference` — the tokenizer looked words up whole and
  fell back to `[UNK]`, so "flashattention" and "photosynthesis" produced meaningless
  embeddings. Now greedy longest-match with `##` continuations.
- **`semantic.rs`** — `ConceptEmbedder` trait, concept embedding index, cosine ranking with
  deterministic tie-breaks. A trait, not a dependency, so `brain-spiking` still builds without
  libtorch.
- **Recall rewritten**: semantic seeds → bidirectional graph expansion → semantic blending of
  graph candidates. Reachability alone cannot separate the branches of a shared relation ("is
  the capital of" links every capital); embeddings alone cannot reach multi-hop answers.
- **Relations excluded by role, not spelling.** The old filter dropped any concept of four
  characters or fewer, which made "atp" permanently unretrievable.
- Ranking constants are env-overridable for tuning (`CORTEX_HOP_DECAY`, `CORTEX_SEMANTIC_BLEND`,
  `CORTEX_DIRECT_WEIGHT`, `CORTEX_SEED_THRESHOLD`).
- `scripts/export_minilm_ts.py` exports all-MiniLM-L6-v2 — mem0's default encoder — and
  verifies the traced graph matches eager execution.

### Competitor adapters
- **`ExternalAdapter`** — line-delimited JSON process bridge for driving real third-party
  memory systems. Reusable for Zep, Cognee, Letta.
- **mem0 worker** driving the real `mem0ai` 2.0.14 library. Result: mem0 OSS profiles as a
  hoarder on retention (no decay, no eviction — by design; its banner sells decay as a paid
  Platform feature).
- **`scenarios::sanity_check()`** — refuses to score a system whose adapter cannot observe its
  own writes. Added after the mem0 adapter used `get_all`'s default `top_k=20` and produced an
  entirely plausible set of scores describing the adapter rather than the system.

## [0.5.0] - 2026-07-31

### Retention pivot

The project's differentiator moves from spiking *recall* to spiking *retention*. Recall was
BFS over a concept graph with an LLM writing the prose — competent but unremarkable, and the
spiking network's contribution to it is not defensible (random wiring, ~10⁻⁶ imprinted
fraction). Memory lifecycle — decay, consolidation, contradiction, forgetting — is where the
biology actually buys something, and where the agent-memory field has an admitted gap.
See `docs/RETENTION.md`.

### Memory lifecycle on the concept graph
- Associations are now `Edge`s with TACOS dual weights: `fast` (7-day half-life) and `slow`
  (365-day half-life), plus timestamps, access count, write-time salience and provenance
- Decay is a function of elapsed wall-clock time, not of how often sleep is invoked
- `consolidate()` migrates fast weight into slow weight in proportion to
  `max(salience, access_count/8)` — a fact becomes durable by arriving important or by
  turning out to be important
- Sub-threshold edges are pruned, and concepts left with no edges are reclaimed
- Recall marks the edges it traverses: retrieval is rehearsal
- Write-time salience is gated by dopamine and acetylcholine at the moment of learning
- Lifecycle state persists to `data/edges.json`; `triples.log` remains the event log
- Replayed knowledge keeps its original age instead of coming back fresh on every restart

### Contradiction resolution
- A new object on a **functional** relation suppresses the object it replaces
- Multi-valued relations ("uses", "compresses") are left to accumulate — over-eager
  contradiction deletes correct knowledge, which is the worse failure
- Suppression scales inversely with corroboration; consolidated weight takes half the damage

### Verifiable erasure
- `POST /api/brain/forget` removes a concept, its edges, its log lines and any orphaned
  neighbours, and returns a receipt with a real post-condition re-inspection
- Returns HTTP 500 if erasure ran but residue remained
- Erased neuron slots are never recycled

### New endpoints
- `GET /api/brain/retention/stats` — durable vs volatile weight, never-recalled, at-risk
- `POST /api/brain/retention/consolidate` — on-demand consolidation pass
- `POST /api/brain/forget` — verifiable erasure

### Correctness and performance
- Adjacency index replaces a full scan of every edge per frontier node per hop in BFS
- Reverse `id -> name` index replaces an O(n) linear scan that ran once per result row
- The noise-concept blacklist is defined once instead of being duplicated in three places
- `KnowledgeEngine` gained a clock seam (`set_clock` / `advance_days`) so long-run retention
  can be tested and simulated without waiting for real months to pass

### Documentation honesty
- README no longer claims "knowledge lives in the weights, not in a database". It did not.
  The concept association graph is the substrate of record; `docs/RETENTION.md` states
  plainly what is and is not load-bearing.

## [0.4.0] - 2026-04-06

### Spiking Recall Resurrection
- Fire BFS-discovered concepts into the 2B-synapse spiking network
- 30-step propagation through association cortex with raised synaptic clamp (1.5)
- Neuromodulator-driven recall: focused mode (high ACh) for single-topic, broad mode (high NE) for cross-domain
- Emergent associations discovered through lateral neural pathways
- Example: querying "TurboQuant" activates "sparse", "word into vector" from different topics
- Confidence tags: [confirmed] (BFS+spiking), [explicit] (BFS only), [emergent] (spiking only)

### Synaptic Knowledge Imprinting
- When triples are learned, strengthen actual CSR weights between concept assembly neurons
- 803 synapses imprinted per 13-triple learning batch (delta 0.8/0.8/0.4)
- Persisted triples re-imprinted on startup
- Imprinted weights cap at 1.0 (2x the normal 0.5 background)

### Persistent Cumulative Knowledge
- Triples persist to `data/triples.log` (pipe-delimited, append-only)
- Topic registry in `data/topics.json` (deduplication, provenance)
- Knowledge survives server restarts: 24 topics, 816 concepts, 1195 associations
- Weight cap raised to 2.0 for multi-source reinforcement

### Cross-Domain Reasoning
- Bidirectional BFS: query matches 2+ concept clusters, BFS from both sides, find bridge nodes
- Bridge concept detection: "kv cache" shared between TurboQuant and FlashAttention
- Cross-domain answers: LLM connects knowledge from different YouTube videos
- Topic provenance tracking on ConceptRegistry

### New API Endpoints
- `POST /api/brain/learn/batch` — learn multiple videos `{"videos": [{url, topic}, ...]}`
- `GET /api/brain/knowledge/stats` — topics, concepts, associations, bridges, top connected

## [0.3.0] - 2026-04-06

### LLM-Powered Triple Extraction
- Replaced rule-based SVO parser with LLM-powered extraction (Ollama)
- Batched sentences (10 per call) for efficient extraction
- Example: "TurboQuant compresses the KV cache" now extracts `TurboQuant|compresses|KV cache`
- Noise filtering: rejects prompt echoes, long rambling objects, meta-text
- Rule-based fallback when Ollama is unavailable

### Batch Learning
- Triple queue now drains all pending triples in a single tick
- 12 triples learned in 0.000s (previously 48s at 1 per 2s tick)

### Improved Recall Quality
- Filtered relation verbs ("is", "are", "relates-to") from recall output
- Only substantive concept names returned as associations

### Stronger LLM Integration
- System prompt now instructs LLM to use brain knowledge as factual learned data
- LLM answers are grounded in brain associations, not hedged guesses

### Triple Extraction Quality (Rule-Based Fallback)
- Sentence-boundary splitting for multi-sentence chunks
- Expanded noise filters: filler subjects, commas, single junk words
- Topic-anchored extraction: catches key phrases near topic even without SVO
- Stop word list expanded (50+ words)

## [0.2.0] - 2026-04-05

### Direct Concept Association Matrix
- Replaced 500M-synapse STDP simulation with HashMap-based associations
- learn_triple: 3 hash map updates (S→R, R→O, S→O edges)
- recall_chain: BFS through association graph (instant)
- Learning went from 90s/triple to 0ms/triple

### GPU Spike Delivery
- Optional CUDA acceleration via tch/libtorch
- COO format on GPU, scatter_add spike delivery
- Feature-gated: `--features gpu`

### Performance Optimizations
- CSR prefetching (x86_64 _mm_prefetch)
- Sorted spike delivery for cache locality
- `target-cpu=native` for SIMD auto-vectorization
- Thread-local reusable buffers for synaptic delivery

## [0.1.0] - 2026-04-04

### Initial Release
- 10 brain regions, 2M ALIF neurons, 2B CSR synapses
- Three-factor STDP with eligibility traces
- TACOS dual-weight synapses for continual learning
- 4 neuromodulators (dopamine, acetylcholine, norepinephrine, serotonin)
- Cell assemblies (~100 neurons per concept)
- Foundation model encoders: DINOv2, CLIP, Whisper, MiniLM
- YouTube video learning pipeline
- 60+ API endpoints via axum
- Sleep consolidation (NREM replay + REM noise + structural pruning)
- PolyForm Noncommercial 1.0.0 license
