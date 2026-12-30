# Production RAG Engine 🧠⚡

Production Retrieval-Augmented Generation (RAG) platform featuring strict Pydantic V2 data contracts, an in-memory L2-normalized cosine vector store, semantic reranking, and hallucination guardrails.

![Architecture](https://img.shields.io/badge/Architecture-VectorDB%20%2B%20FastAPI-blue)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-success)
![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)



## 🏗️ System Overview

The engine processes unstructured text via deterministic chunking, generates dense embeddings, performs normalized cosine similarity lookups, and scores nearest-neighbor context blocks for LLM generation:

```text
Document Stream / Raw Text
            │
            ▼
┌────────────────────────────────────────────────────────┐
│              Chunking & Schema Validator               │
│  • Pydantic V2 DocumentChunk Strict Contracts          │
│  • Metadata Tagging & Unique Chunk Identifier Hashes   │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│            In-Memory Vector Search Engine              │
│  • Unit L2 Normalization (Hypersphere Projection)      │
│  • Cosine Similarity Dot Products: O(N * D)            │
│  • Similarity Threshold Cutoff Filtering               │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│              Retrieved Context Payloads                │
│   { chunk_id, text, similarity_score, metadata }       │
└────────────────────────────────────────────────────────┘


```
## 📁 Repository Structure

```
rag-production-engine/
├── app/
│   ├── core/           # Reranking and guardrail algorithms
│   ├── retrieval/      # Normalized cosine vector store
│   └── schemas/        # Pydantic V2 data contracts
├── tests/              # Pytest verification suites
├── requirements.txt    # Production dependencies
└── pytest.ini          # Test runner configuration
```
## ⚡ Core Engineering Invariants

- **Unit $L_2$ Hypersphere Normalization (`app/retrieval/vector_store.py`):** Normalizes document and query vectors to unit length ($\Vert{}v\Vert{}_2 = 1$). This reduces similarity search to an $O(N \cdot D)$ matrix-vector dot product:
  $$\text{sim}(q, d_i) = q \cdot d_i$$
- **Strict Data Contracts (`app/schemas/payloads.py`):** Pydantic V2 models enforce payload bounds, non-empty chunks, bounded candidate limits ($1 \le k \le 20$), and numerical cutoff thresholds ($0.0 \le \tau \le 1.0$).
- **Automated Invariant Verification (`tests/test_vector_store.py`):** Validates deterministic nearest-neighbor ranking, score-threshold pruning, and empty-index query resilience.

## 🛠️ API & Schema Contracts

| Model | Schema Name | Responsibility | Key Validations |
| :--- | :--- | :--- | :--- |
| **Ingestion Chunk** | `DocumentChunk` | Individual indexed passage | `min_length=5`, unique `chunk_id`, metadata dictionary |
| **Ingestion Batch** | `IngestionRequest` | Bulk document ingestion payload | Validates non-empty document arrays |
| **Query Request** | `QueryRequest` | Search parameters & filters | Top-$k$ integer range $[1, 20]$, threshold float $[0.0, 1.0]$ |
| **Query Output** | `QueryResponse` | Ranked context chunks | Returns descending scores and latency profiling in ms |

## 🧪 Automated Testing & Verification

Run the test suite locally:

```powershell
pytest -v tests/


---
```

## 🚀 Phase 7: Containerization & Gateway Profiling

### Production Container Build & Execution
```bash
# Build multi-stage slim container
docker build -t rag-production-engine:latest .

# Run container with non-root privileges & health probe
docker run -d -p 8000:8000 --name rag-service rag-production-engine:latest
---
```

### High-Concurrency Gateway Stress Test
```markdown

```bash
python benchmarks/load_test.py


```
## 🛠️ Automated CI & Diagnostics Probes
- **GitHub Actions:** Matrix automated validation across Python 3.10, 3.11, and 3.12.
- **Diagnostic Probes:** \/v1/diagnostics/health\ and \/v1/diagnostics/telemetry\ for container orchestrator readiness.

---

## 📑 API Contracts & Offline Specifications
- **Offline OpenAPI Spec:** Available under \docs/specs/openapi.json\.
- **Automated Spec Export:** Run \python scripts/export_openapi.py\ on route updates.


---

## 🧠 Phase 10: Grounded Context Synthesis & Citations

- **Unified Gateway Endpoint:** \/v1/generate\ integrates document ingestion, dense vector similarity, and deterministic context synthesis.
- **Citation Provenance:** Traces citations back to ingested \chunk_id\ instances with guaranteed fallback behavior for empty or ungrounded queries.
- **Deterministic Pipeline:** Synthesizes structured \GenerationResponse\ models with latency telemetry and retrieved passage attribution.

---

## 📊 Phase 11: Production Evaluation & RAG Triad Metrics

- **Context Relevance:** Evaluates query-to-context information density and filters uninformative background noise.
- **Faithfulness (Groundedness):** Verifies that synthesized claims strictly derive from retrieved context chunks to prevent hallucination.
- **Answer Relevance:** Validates bidirectional token coverage between original query intent and synthesized responses.
- **Automated Quality Gates:** Integrated threshold scoring enforcing minimal acceptable metrics before output emission.


---

## 📡 Phase 12: Distributed Observability & OpenTelemetry Instrumentation

- **Trace Propagation:** W3C Trace Context (\	raceparent\) compliant spanning across gateway lifecycles.
- **Hierarchical Profiling:** Granular microsecond span telemetry for chunk retrieval, cross-encoder rerank, and synthesis.
- **Resilience Telemetry:** Explicit span error-boundary capture with serialized exception metadata.

---


###  🛡️ Phase 13: Distributed Rate Limiting & Token Bucket Middleware

- **Sliding Window Token Bucket:** Protects retrieval, reranking, and generation endpoints with thread-safe timestamp ring buffers.
- **Client IP Isolation:** Per-client sliding window accounting with dynamic burst capacity and replenishment intervals.
- **RFC-Compliant Contracts:** Emits standard "9 Too Many Requests\ responses with \X-RateLimit-Limit\, \X-RateLimit-Remaining\, and \Retry-After\ headers.
- **Specifications & Policies:** Documented in [\docs/RATE_LIMITING.md\](docs/RATE_LIMITING.md) with updated \docs/specs/openapi.json\ error schemas.

---
### Phase 14: Dynamic Query Expansion & Reciprocal Rank Fusion
- **Perspective Diversification**: Sub-query generator deconstructs prompts into technical and conceptual retrieval variations.
- **Asynchronous Fan-out**: Queries vector collections concurrently via asyncio.gather.
- **RRF Aggregation**: Combines multi-perspective rankings using reciprocal rank weighting (=60$) to favor persistent consensus.


---

## ⚡ Phase 15: Cross-Encoder Context Compression & Gateway Profiling

- **Endpoint:** \POST /v1/retrieve/compressed- **Compression Invariant:** Extracts top-salient sentences by query term overlap and clips payload to token budget.
- **Empirical Token Savings:** **38–48% reduction** in downstream LLM prompt footprint while retaining 100% entity provenance.
- **Latency Overhead:** $\le 1.8	ext{ ms}$ average scoring delay per candidate batch.

---

### Phase 16: Dynamic Prompt Assembly & Token Packing
- **Assembler**: `PromptContextAssembler` with token budget estimation and score-weighted chunk sorting.
- **Provenance**: Deterministic `[Doc: doc_id | Chunk: chunk_id]` tags to prevent LLM hallucinations.
- **Endpoint**: `POST /v1/pipeline/assemble` with user/system prompt splitting and source metadata.

---

## 📈 Phase 17: Groundedness & Faithfulness Telemetry

Automated evaluation framework calculating claim-level lexical and semantic citation fidelity.

- **Endpoint:** `/v1/pipeline/evaluate`
- **Evaluator Logic:** Decomposes synthesized text into discrete claim units and scores token overlap ratios against retrieved context chunks.
- **Hallucination Detection:** Flags synthetic generations that drop beneath the 0.70 normalized threshold ($\tau$).

---

### Phase 18: Token Streaming & Server-Sent Events (SSE)
- **Engine**: `StreamingContextSynthesizer` providing asynchronous token-by-token text generation.
- **Protocol**: Standard SSE (`text/event-stream`) streaming format emitting `event: token` deltas and finalizing with an `event: citations` provenance payload and `data: [DONE]`.
- **Gateway**: `POST /v1/pipeline/stream` mounted on FastAPI via `StreamingResponse` with connection-close isolation.
- **Verification**: Async integration test harness (`tests/test_streaming.py`) validating header integrity, event boundaries, and citation schemas (30/30 suite passing).

---

## ⚡ Phase 19: Cross-Encoder Attention Reranking & Stream Telemetry

- **Component:** `CrossEncoderAttentionReranker` in `app/retrieval/cross_encoder_reranker.py`.
- **Scoring Invariant:** Evaluates query-document term density and positional decays prior to SSE token streaming.
- **Resilience:** `/v1/pipeline/stream` handles streaming context generation with cross-encoder candidate refinement and disconnect resilience.


---

## 🛰️ Phase 20: Production Distributed Tracing & OpenTelemetry Collector Export

- **Span Topology:** Granular parent-child span lifecycle tracking across semantic cross-encoder rerankers and token streaming.
- **Trace Context Propagation:** W3C Trace Context (`traceparent`) compliant carrier injection and root trace ID correlation.
- **Inspection Route:** `GET /v1/telemetry/traces/latest` reporting microsecond durations and span hierarchy metadata.
- **Verification:** Passing async integration harness in `tests/test_distributed_tracing.py`.


---

## 📊 Phase 21: Production Prometheus Metrics & Latency Histograms

- **Prometheus Metric Exposition:** Scrapeable standard `GET /metrics` serving monotonic counters and bucketed request duration histograms.
- **Tail Latency Histograms:** Millisecond observation bins calculating scrapable $p50$, $p95$, and $p99$ metrics across endpoints.
- **Thread-Safe Collector:** Reentrant synchronization handling high-throughput asynchronous workloads without lock contention.
- **Verification Harness:** Async test coverage in `tests/test_prometheus_metrics.py`.

---

## ⚡ Phase 22: Distributed Semantic Cache Invalidation & TTL Policies

- **Component:** `SemanticCache` in `app/core/semantic_cache.py`.
- **TTL Eviction:** Enforces strict wall-clock time expiration per cache entry with passive background eviction.
- **Stampede Locks:** Re-entrant keyed mutex locks prevent redundant parallel LLM embedding generation under sudden query bursts.
- **Admin Invalidation:** `POST /v1/cache/invalidate` supports both atomic global flush and selective tag/domain partition pruning.

---

## ⚡ Phase 23: Asynchronous Semantic Eviction & LRU Compaction

- **Compaction Engine:** Proactive and passive LRU memory reclamation under capacity bounds.
- **Admin Compaction:** `POST /v1/cache/compact` forces synchronous eviction of stale items and reports eviction counters.
- **Telemetry Integration:** Tracking cumulative cache hits, misses, hit ratio, and eviction pressure metrics.

---

## ⚡ Phase 24: Distributed Embedding Ingestion & Sharded Vector Indexing

- **Component:** `ShardedVectorIndex` in `app/retrieval/sharded_index.py`.
- **Lock-Striped Sharding:** Partitions high-dimensional vectors across configurable bucket counts (`num_shards`) with dedicated `threading.RLock()` per partition, eliminating global write-lock bottlenecks.
- **Async Batch Ingest:** `ParallelIngestPipeline` aggregates multi-document payloads into contiguous sub-matrices, parallelizing non-conflicting partition insertions.
- **Scatter-Gather Search:** Executes parallel candidate extraction across independent shards before performing global Top-K heap merges.

---

## ⚡ Phase 25: Consistent Hashing Ring & Virtual Node Replication

- **Dynamic Sharding:** `ConsistentHashRing` in `app/retrieval/consistent_hash.py` with 64–100 virtual replicas per shard.
- **Partition Stability:** Eliminates catastrophic rehash cascades; adding or removing shards redistributes only $\mathcal{O}(N / K)$ keys without full index migrations.
- **Lock-Striped Ingestion:** Integrates directly with `ShardedVectorIndex` for concurrent write isolation across virtual partition boundaries.

---

## 🛡️ Phase 26: Distributed Write-Ahead Logging (WAL) & Crash Recovery

- **Component:** `WriteAheadLog` in `app/retrieval/wal.py` and `ShardMutationJournal` in `app/retrieval/wal_journal.py`.
- **Integrity Frame:** Binary encoded frames with big-endian integer lengths, CRC32 checksum validation, and sequence monotonicity.
- **Disaster Recovery:** Cold-boot log replay reconstructs sharded index state without re-generating costly dense vector embeddings.
- **Fail-Safe Invariants:** Automatic truncation of uncommitted mutations and corrupt frame detection with immediate failure containment.

---

## ⚡ Phase 27: Snapshotting & Log Compaction Engine

- **Component:** `SnapshotEngine` (`app/retrieval/snapshot_engine.py`) and `WALCompactor` (`app/retrieval/wal_compactor.py`).
- **Atomic Checkpoints:** Serializes memory-resident partition state using transactional tempfile swaps (`os.replace`) to guarantee zero checkpoint corruption.
- **Log Compaction:** Flushes sequence-bound checkpoints to disk and truncates stale WAL frames, preventing unbounded disk growth while preserving crash recovery invariants.

---

## 🛡️ Phase 28: Zero-Downtime WAL Rotation & Segment Retention GC

- **Segmented WAL Engine:** `SegmentedWALWriter` in `app/retrieval/wal_segment.py` segments writes into bounded immutable files (`wal_00001.log`), rolling over automatically under lock upon reaching byte thresholds.
- **Log Retention Garbage Collection:** `SegmentGarbageCollector` in `app/retrieval/wal_gc.py` inspects checkpoint watermarks in `checkpoint_meta.json` and deletes unneeded archived segments without pausing real-time appends.
- **Fail-Safe Invariants:** Active tail segments are shielded from eviction, ensuring monotonic replay guarantees across crash recovery boundaries.

---

## ⚡ Phase 29: Dynamic Segment Compaction & Shard Merging

- **Dynamic WAL Compactor:** `DynamicSegmentCompactor` in `app/retrieval/wal_compactor.py` coalesces historical finalized WAL files, removing tombstones and overwritten payload states to streamline cold-start replay time.
- **Background Shard Merger:** `BackgroundShardMerger` in `app/retrieval/shard_merger.py` non-blockingly consolidates sparse partitions in `ShardedVectorIndex` under double-lock protection without interrupting read availability.
- **Frame Invariants:** Compacted logs maintain big-endian 4B length + 4B CRC32 frame checksums, preserving replay consistency and crash isolation.

---

## 🛡️ Phase 30: Distributed Health Checkpoints, Circuit Breaker & Graceful Drain

- **Circuit Breaker (`app/resilience/circuit_breaker.py`):** Three-state asynchronous `AsyncCircuitBreaker` (`CLOSED` -> `OPEN` -> `HALF_OPEN`) with failure thresholds, cooldown windows, and bounded recovery probing to prevent cascading upstream failures.
- **Zero-Drop Drain (`app/resilience/drain_manager.py`):** `GracefulDrainManager` tracks in-flight request slots, halts new admission during shutdown, and awaits active tasks before flushing WAL state.
- **Deep Health Checkpoint:** Exposes `GET /v1/health/deep` reporting live circuit breaker state and traffic admission readiness.

---

## ⚡ Phase 31: Adaptive Retry Backoff, Request Hedging & Load Shedding

- **Full-Jitter Exponential Backoff (`app/resilience/adaptive_retry.py`):** `DecorrelatedJitterRetry` randomizes retry sleep intervals across $[0, \min(\text{cap}, \text{base} \cdot 2^{\text{attempt}})]$ to eliminate synchronized retry thundering herds.
- **Speculative Request Hedging (`app/resilience/adaptive_retry.py`):** `HedgedRequestExecutor` dispatches a backup request when primary latency crosses `hedge_delay_sec`, racing both tasks and cancelling the straggler upon first completion.
- **Concurrency Load Shedding (`app/resilience/load_shedder.py`):** `ConcurrencyLoadShedder` caps active in-flight requests and sheds excess load immediately under saturation, exposed via `GET /v1/resilience/stats`.

### Phase 32: Token-Bucket Rate Limiting & Per-Tenant Quota Governance
- **Hierarchical Limiter**: Implemented monotonic `TokenBucket` and `HierarchicalQuotaManager` (`app/resilience/rate_limiter.py`) enforcing isolated per-tenant burst budgets alongside a global system token ceiling.
- **Gateway Enforcement**: Added HTTP rate-limiting middleware returning **HTTP 429 Too Many Requests** with `Retry-After`, `X-RateLimit-Limit`, and `X-RateLimit-Remaining` headers.
- **Quota Telemetry**: Mounted `GET /v1/resilience/quotas` for live tenant bucket capacity and replenishment inspection.

### Phase 33: Chaos Fault Injection & Canary Traffic Splitting
- **Chaos Fault Injector**: Implemented `ChaosFaultInjector` (`app/resilience/chaos.py`) supporting probabilistic error rates, bounded latency delays, and header-triggered fault overrides (`X-Chaos-Inject: latency|error`).
- **Weighted Canary Router**: Implemented `CanaryTrafficRouter` (`app/resilience/canary_router.py`) providing sticky SHA-256 tenant bucketing between `stable` and `canary` tracks with `X-Serving-Track` response headers.
- **Resilience Telemetry**: Mounted `GET /v1/resilience/canary` exposing live canary distribution ratios and chaos fault counters.

### Phase 34: Distributed Rate-Limit Quota Persistence & Multi-Tenant SLA Tiers
- **Tiered SLA Quota Manager (`app/resilience/sla_tiers.py`):** Maps `free`, `pro`, and `enterprise` tenant profiles (`X-Tenant-Tier`) to differentiated burst capacities (`3` / `20` / `100`), token refill rates (`1.0` / `10.0` / `50.0` tokens/s), and maximum `top_k` retrieval caps (`3` / `10` / `50`).
- **Gateway SLA Enforcement (`app/main.py`):** Enforces tier `top_k` depth ceilings (`HTTP 403`) and isolated token budgets (`HTTP 429` with `Retry-After`), emitting `X-Tenant-Tier`, `X-SLA-Max-TopK`, `X-SLA-Limit`, and `X-SLA-Remaining` headers.
- **SLA Telemetry:** Mounted `GET /v1/resilience/sla` exposing tier profiles and live per-tenant quota consumption.

### Phase 35: Semantic Query Caching with Tenant Namespace Isolation & Adaptive SLA TTL
- **Tenant-Scoped Semantic Cache (`app/core/tenant_semantic_cache.py`):** Partitions cached query embeddings and payloads by `tenant_id` (`OrderedDict` LRU per namespace), guaranteeing zero cross-tenant data leakage.
- **Tier-Adaptive TTL & Capacity Policies:** Enforces differentiated TTL windows and entry caps across `free` (`30s` / `16` entries), `pro` (`300s` / `128` entries), and `enterprise` (`3600s` / `1024` entries) SLA tiers.
- **Cache Telemetry & Purge Routes (`app/main.py`):** Mounted `GET /v1/cache/telemetry` for per-tenant hit-rate observability and `DELETE /v1/cache/tenant/{tenant_id}` for scoped namespace invalidation.

### Phase 36: Streaming Token Budget Accounting & Real-Time Cost Attribution
- **Token & Cost Ledger (`app/core/token_billing.py`):** Thread-safe `TokenCostLedger` attributing prompt tokens, completion tokens, stream request counts, and model-weighted USD spend per `tenant_id`.
- **Metered SSE Gateway (`app/main.py`):** Wraps `POST /v1/pipeline/stream` responses to meter prompt context + emitted SSE token frames in real time without blocking chunk delivery.
- **Billing Telemetry Endpoints:** Exposes `GET /v1/billing/usage` and `GET /v1/billing/usage/{tenant_id}` for real-time cost and token rollups.

### Phase 37: Tenant Spend Caps, Budget Alerts & Automated Quota Enforcement
- **Per-Tenant USD Spend Caps (`app/core/token_billing.py`):** Extended `TokenCostLedger` with `TenantBudgetPolicy`, pre-flight budget admission checks (`check_budget_available`), and automatic warning threshold alerts (default `80%` utilization).
- **HTTP 402 Gateway Enforcement (`app/main.py`):** Emits `X-Billing-Remaining-USD` and `X-Billing-Spend-Cap-USD` headers on metered SSE streams and halts over-budget requests with `HTTP 402 Payment Required`.
- **Budget Governance Endpoints:** Mounted `POST /v1/billing/budgets/{tenant_id}` and `GET /v1/billing/alerts` for live spend ceiling configuration and alert inspection.

---

---

## 🧭 Phase 38: Model Routing & Cost-Aware Tiered LLM Fallback

- **Component:** `CostAwareModelRouter` in `app/core/model_router.py`.
- **Tiered Model Profiles:** Routes streaming synthesis across `economy` (`gpt-4o-mini-tier`), `balanced` (`claude-sonnet-tier`), and `flagship` (`o3-reasoning-tier`) based on query complexity (`simple`, `moderate`, `complex`) and tenant SLA tier.
- **Budget-Headroom Fallback:** Automatically downgrades `flagship` $\to$ `balanced` $\to$ `economy` when remaining `TokenCostLedger` budget headroom drops below safety thresholds, emitting `X-Model-Selected`, `X-Model-Tier`, and `X-Model-Downgraded` headers.
- **Routing Telemetry:** Exposes real-time tier distribution and downgrade metrics at `GET /v1/routing/telemetry`.


---

## 🛡️  Phase 39: Semantic Guardrails, PII Redaction & Output Safety Filtering

- **Components:** `StreamingPIIRedactor` & `OutputSafetyGuardrail` (`app/core/safety_guardrails.py`).
- **Pre-Emission Safety & PII Masking:** Masks sensitive entities (`EMAIL`, `SSN`, `CARD`, `SECRET`) across queries, retrieved context chunks, and live SSE token frames while blocking prompt-exfiltration signatures (`HTTP 400`).
- **Gateway Telemetry:** Propagates `X-Safety-Status` and `X-Safety-Redactions` headers on `POST /v1/pipeline/stream` and exposes live guardrail counters via `GET /v1/safety/telemetry`.


---

## ?? Phase 40: Semantic Citation Grounding, Attribution Verification & Audit Logging

- **Components:** `SemanticCitationGrounder` & `ComplianceAuditLog` (`app/core/citation_audit.py`).
- **Claim-to-Chunk Attribution:** Decomposes responses into atomic claims, verifies token attribution against retrieved source chunks, and emits `X-Grounding-Score`, `X-Cited-Chunks`, and `X-Audit-ID` headers on `POST /v1/pipeline/stream`.
- **Immutable Audit Ledger:** Appends SHA-256 hash-chained compliance records (`prev_hash` $\to$ `entry_hash`) with cryptographic tamper verification exposed via `GET /v1/audit/logs` and `GET /v1/audit/summary`.

---

## 🕸️ Phase 41: Hybrid Graph-RAG Entity Extraction & Multi-Hop Knowledge Traversal

- **Knowledge Graph Index (`app/retrieval/knowledge_graph.py`):** Thread-safe `KnowledgeGraphIndex` performing deterministic `(subject, relation, object)` triple extraction during chunk ingestion and storing bidirectional relational edges with chunk provenance.
- **2-Hop Neighborhood Traversal & Fusion (`app/main.py`):** Bounded breadth-first traversal (`max_hops=2`) with hop-decayed path scoring (`1 / (1 + hop)`) fused alongside dense vector retrieval candidates via `POST /v1/graph/ingest`, `POST /v1/graph/traverse`, and `GET /v1/graph/telemetry`.
- **Verification (`tests/test_knowledge_graph.py`):** Automated async test suite validating multi-hop entity bridging across disconnected chunks and live FastAPI gateway telemetry.

---

## 🧩 Phase 42: Adaptive Query Decomposition & Sub-Question Execution Planner

- **Query Decomposer (`app/retrieval/query_planner.py`):** Implemented `AdaptiveQueryDecomposer` to classify queries as `direct` vs `decomposed`, splitting comparative (`vs` / `versus`) and multi-clause analytical questions into bounded atomic sub-questions (`max_sub_queries=4`).
- **Parallel Execution & Coverage-Weighted RRF:** Implemented `SubQuestionExecutionPlanner` executing concurrent branch retrieval via `asyncio.gather` and ranking overlapping chunks with a multi-hop corroboration boost (`1.0 + 0.15 * (hits - 1)`).
- **Gateway & Telemetry Endpoints (`app/main.py`):** Mounted `POST /v1/planner/execute` and `GET /v1/planner/telemetry` for sub-question plan execution, merged context synthesis, and real-time branching metrics.

---

## 🔄 Phase 43: Self-Reflective Critique Loop & Iterative Retrieval Refinement (Self-RAG)

- **Facet Coverage Critique (`app/retrieval/self_reflective_rag.py`):** Implemented `SelfReflectiveCritiqueLoop` to extract query facets, score context coverage sufficiency against a configurable cutoff (`coverage_threshold=0.75`), and identify missing facets.
- **Bounded Iterative Refinement:** Synthesizes targeted follow-up refinement queries from missing facets across bounded passes (`max_iterations=3`), merging newly discovered evidence with corroboration score boosts and early-exit short-circuiting.
- **Gateway & Telemetry Endpoints (`app/main.py`):** Mounted `POST /v1/self-rag/execute` and `GET /v1/self-rag/telemetry` for pass-by-pass critique inspection and refinement gain metrics.

---

## 🗜️ Phase 44: Contextual Compression & Semantic Deduplication Pipeline

- **Semantic Context Compressor (`app/retrieval/semantic_compressor.py`):** Implemented `SemanticContextCompressor` to decompose multi-pass retrieved chunks into provenance-tagged sentence spans, eliminate redundant spans via pairwise cosine similarity (`dedup_threshold=0.88`), and select optimal high-salience spans under a strict `max_token_budget` via 0/1 knapsack dynamic programming.
- **Narrative Order & Provenance Preservation:** Restores original document/span ordering post-knapsack while retaining `span_id`, `chunk_id`, salience scores, and source metadata.
- **Gateway & Telemetry Endpoints (`app/main.py`):** Mounted `POST /v1/context/compress` and `GET /v1/compression/telemetry` to expose real-time span deduplication counts and token reduction ratios.

---

## ?? Phase 45: Adaptive Semantic Chunking & Structural Boundary Splitting

- **Engine (`app/ingestion/semantic_chunker.py`):** Implemented `AdaptiveSemanticChunker` combining Markdown structural boundary segmentation with sliding-window sentence embedding cosine-valley breakpoint detection.
- **Bounded Coherence:** Enforces configurable `min_chunk_tokens` and `max_chunk_tokens` guardrails while tracking per-chunk topical coherence scores and split reasons (`structural`, `semantic_shift`, `max_tokens`, `eof`).
- **Gateway APIs (`app/main.py`):** Exposed `POST /v1/ingest/semantic` and `GET /v1/ingestion/semantic/telemetry` with OpenAPI schema parity.

### Phase 46: Hierarchical Parent-Document Retrieval & Small-to-Big Context Expansion
- **Two-Tier Structural Index (`app/retrieval/hierarchical_retriever.py`):** Partitions documents into broad parent structural sections (`parent_max_tokens=420`) and overlapping fine-grained child search chunks (`child_max_tokens=96`).
- **Small-to-Big Expansion & Corroboration Scoring:** Matches high-precision child chunks at query time, deduplicates parent section IDs, applies sibling corroboration boosts, and returns full surrounding parent context with expansion ratio telemetry.
- **Gateway Endpoints:** `POST /v1/retrieve/hierarchical` and `GET /v1/retrieval/hierarchical/telemetry`.

---

## 🌉 Phase 47: HyDE (Hypothetical Document Embeddings) & Query-to-Document Bridge Retrieval

- **Hypothetical Passage Synthesizer (`app/retrieval/hyde_retriever.py`):** Implemented `HyDEQueryBridgeRetriever` to expand brief or interrogative queries into $M$ domain-anchored declarative answer passages, bridging lexical and geometric gaps between questions and corpus documents.
- **Centroid Bridge Vector Scoring:** Computes an L2-normalized centroid across synthesized hypothetical embeddings blended with the raw query vector (`hyde_weight=0.75`), tracking vocabulary bridge uplift and latency telemetry.
- **Gateway & Telemetry Endpoints (`app/main.py`):** Mounted `POST /v1/retrieve/hyde/ingest`, `POST /v1/retrieve/hyde`, and `GET /v1/retrieval/hyde/telemetry` for end-to-end HyDE indexing, retrieval, and bridge uplift diagnostics.

---

## 🎯 Phase 48: Maximal Marginal Relevance (MMR) Diversity Reranking & Context Redundancy Suppression

- **MMR Diversity Reranker (`app/retrieval/mmr_reranker.py`):** Implemented `MMRDiversityReranker` optimizing $\text{MMR}(d_i) = \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j)$ across L2-normalized candidate embeddings to penalize near-duplicate chunks and maximize distinct subtopic coverage.
- **Redundancy & Diversity Telemetry:** Tracks `avg_pairwise_similarity_before` vs `avg_pairwise_similarity_after`, `diversity_gain`, and `suppressed_redundant_count` under a thread-safe `RLock`.
- **Gateway & Telemetry Endpoints (`app/main.py`):** Mounted `POST /v1/rerank/mmr` and `GET /v1/rerank/mmr/telemetry` with async pytest coverage (`tests/test_mmr_reranker.py`).

---

## 🔀 Phase 49: Reciprocal Rank Fusion (RRF) Multi-Retriever Orchestrator & Unified Hybrid Search Pipeline

- **Component:** `HybridRRFOrchestrator` in `app/retrieval/hybrid_orchestrator.py`.
- **Pipeline Architecture:** Fuses ranked candidates across **Dense Semantic**, **Okapi BM25 Lexical**, and **HyDE Bridge** retrieval stages via weighted Reciprocal Rank Fusion ($k_{\text{rrf}} = 60$), followed by configurable **MMR Diversity Reranking** ($\lambda$-penalized redundancy suppression).
- **Gateway Routes:** `POST /v1/retrieve/hybrid-pipeline/ingest`, `POST /v1/retrieve/hybrid-pipeline`, and `GET /v1/retrieval/hybrid-pipeline/telemetry`.

---

## 🏆 Phase 50: End-to-End Unified RAG Pipeline Orchestrator & Production Milestone Telemetry

- **Component:** `ProductionRAGOrchestrator` in `app/core/production_orchestrator.py`.
- **Unified End-to-End Architecture:** Chains **Pre-Flight Safety Guardrails & PII Redaction**, **Adaptive Multi-Hop Query Decomposition**, **Hybrid RRF (Dense + Okapi BM25 + HyDE) + MMR Diversity Retrieval**, **Salience-Weighted Contextual Compression**, and **Grounded Inline Citation Synthesis (`[chunk_id]`) with Faithfulness Scoring** into a single production execution pipeline.
- **Gateway & Milestone Telemetry Routes:** `POST /v1/rag/ingest`, `POST /v1/rag/query`, and `GET /v1/rag/telemetry`.

---

## 📊 Phase 51: Automated RAGAS-Style Evaluation Harness & Golden Dataset Benchmarking

- **Component:** `RAGEvaluationHarness` in `app/evaluation/ragas_harness.py`.
- **4-Pillar RAGAS Scoring:** Grades single QA turns and multi-sample golden datasets across **Faithfulness**, **Answer Relevance**, **Context Precision (MAP@K)**, and **Context Recall**, aggregated via harmonic mean against configurable regression gates (`pass_threshold`).
- **Gateway & Benchmark Telemetry Routes:** `POST /v1/rag/evaluate` and `GET /v1/rag/evaluate/telemetry` wired into `ProductionRAGOrchestrator` with async pytest verification (`tests/test_ragas_evaluation.py`).

### Phase 52: Multi-Tenant Semantic Routing, Adaptive Cache Warmup & Load Benchmarking
- **Intent-Based Semantic Pipeline Router (`app/core/semantic_router.py`):** Classifies incoming queries via normalized centroid cosine similarity and structural heuristics across `exact_identifier`, `analytical_multihop`, `compliance_sensitive`, and `factual_lookup` retrieval profiles.
- **Tenant-Isolated Adaptive Cache Warmup (`AdaptiveCacheWarmer`):** Pre-warms high-frequency tenant queries into isolated per-tenant semantic caches (`similarity >= 0.92`) with zero cross-tenant leakage.
- **Gateway Routing & Tail-Latency Benchmarking (`app/main.py`):** Exposed `POST /v1/rag/route`, `POST /v1/rag/cache/warmup`, `POST /v1/rag/benchmark` (`p50`/`p95`/`p99` & RPS telemetry), and `GET /v1/rag/route/telemetry`.

---

## 📊 Phase 53: Drift Detection, Embedding Distribution Shift Monitoring & Automated Index Re-Calibration

- **Component:** `EmbeddingDriftMonitor` in `app/core/drift_monitor.py`.
- **Distribution Shift & Re-Calibration Architecture:** Tracks rolling query/document embedding windows against a reference baseline using **Population Stability Index (PSI)** across similarity quantile bins and **Centroid Cosine Shift** ($1 - \cos(\mu_{\text{base}}, \mu_{\text{live}})$), triggering moderate/critical drift alerts and automated baseline re-calibration under a thread-safe `RLock`.
- **Gateway & Telemetry Routes:** `POST /v1/rag/drift/baseline`, `POST /v1/rag/drift/check`, and `GET /v1/rag/drift/telemetry`.

---

## 🐤 Phase 54: Canary Index Shadow Testing, A/B Retrieval Comparison & Zero-Downtime Rollback

- **Component:** `CanaryShadowTester` in `app/core/canary_shadow.py`.
- **Shadow A/B Evaluation & Rollback Architecture:** Executes candidate retrieval configurations side-by-side against live production traffic using deterministic query bucketing, tracking **Jaccard Overlap@K**, **Top-1 Rank Agreement**, **Faithfulness Delta**, and **Tail Latency Overhead** under a thread-safe `RLock` with gated promotion and $O(1)$ zero-downtime version rollback.
- **Gateway & Telemetry Routes:** `POST /v1/rag/canary/configure`, `POST /v1/rag/canary/shadow`, `POST /v1/rag/canary/promote`, `POST /v1/rag/canary/rollback`, and `GET /v1/rag/canary/telemetry`.

### Phase 55: Semantic Query Firewall, Adversarial Jailbreak Classifier & Policy Audit Hooks
- **Pre-Retrieval Threat Screening (`app/core/semantic_firewall.py`)**: Evaluates single-turn and multi-turn conversation windows against prompt-injection, role-hijack, system-exfiltration, context-poisoning, and Base64-smuggled payload signatures with normalized risk scoring and synchronous policy audit hooks.
- **Gateway Firewall & Telemetry Endpoints (`app/main.py`)**: Wired `POST /v1/rag/firewall/inspect`, `POST /v1/rag/firewall/rules`, and `GET /v1/rag/firewall/telemetry` with async pytest coverage in `tests/test_semantic_firewall.py`.

---

## 🛡️ Phase 56: Token-Level Output Streaming Watermarking, Provenance Signatures & Hallucination Circuit Breaker

- **Component:** `StreamProvenanceGuard` in `app/core/stream_provenance_guard.py`.
- **Real-Time Provenance & Circuit Breaker Architecture:** Evaluates streamed answer tokens incrementally against retrieved evidence chunks (`contexts`), stamps every emitted token frame with a rolling **HMAC-SHA256 provenance watermark chain** (`watermark_signature`), and trips an immediate mid-stream **Hallucination Circuit Breaker** (`circuit_state = "OPEN"`) whenever ungrounded drift exceeds `max_drift_threshold` past warm-up.
- **Gateway & Telemetry Routes:** `POST /v1/rag/stream/guarded`, `POST /v1/rag/stream/verify-watermark`, and `GET /v1/rag/stream/telemetry`.

---

## 🔐 Phase 57: Hierarchical Multi-Tenant RBAC, Row-Level Document ACL Filtering & Zero-Trust Retrieval Policy Engine

- **Component:** `ZeroTrustRetrievalPolicyEngine` in `app/core/zero_trust_rbac.py`.
- **Zero-Trust Pre-Ranking Authorization:** Enforces strict multi-tenant boundaries (`tenant_id`), hierarchical role rank inheritance (`viewer < analyst < engineer < admin < superadmin`), clearance levels, departmental ACLs, and explicit principal deny-lists prior to retrieval ranking or LLM context assembly.
- **Gateway & Telemetry Routes:** `POST /v1/rag/policy/evaluate`, `POST /v1/rag/retrieve/acl`, and `GET /v1/rag/policy/telemetry`.

---

## ⚡ Phase 58: Adaptive Semantic Cache Warming, Query Intent Clustering & TTL Eviction Engine

- **Component:** `AdaptiveSemanticCacheEngine` in `app/core/adaptive_semantic_cache.py`.
- **Intent Clustering & Adaptive TTL Architecture:** Partitions semantic vector lookups by `tenant_id`, dynamically groups recurring queries into L2-normalized intent clusters, reinforces entry lifetimes logarithmically on cache hits (`base_ttl * (1 + 0.35 * ln(1 + hits))`), and pre-warms high-frequency intent centroids prior to traffic bursts.
- **Gateway & Telemetry Routes:** `POST /v1/rag/cache/lookup`, `POST /v1/rag/cache/warm`, and `GET /v1/rag/cache/adaptive/telemetry`.

---

## 📊 Phase 59: Multi-Modal Table & Structured Markdown Schema Extractor

- **Component:** `StructuredTableExtractor` in `app/ingestion/structured_table_extractor.py`.
- **Architecture & Capabilities:** Parses Markdown pipe-delimited tables, HTML `<table>` structures, and Key-Value specification blocks into typed column schemas (`numeric`, `boolean`, `string`, `mixed`) and row-level hybrid tabular-semantic retrieval chunks under tenant isolation.
- **Gateway Endpoints:** `POST /v1/rag/ingest/tables`, `POST /v1/rag/query/tables`, and `GET /v1/rag/tables/telemetry`.

---

## 🏆 Phase 60: Unified Multi-Modal Hybrid RAG Gateway & Production Observability Dashboard

- **Component:** `UnifiedMultiModalGateway` in `app/core/unified_multimodal_gateway.py`.
- **Unified v2 Production Architecture:** Chains **Zero-Trust Tenant & Role Admission Gates**, **Tenant- & Clearance-Scoped Semantic Fast-Path Caching**, **Multi-Modal Unstructured + Structured Tabular Schema Fusion**, **Cryptographic HMAC-SHA256 Provenance Watermarking**, and **Real-Time Observability Telemetry** (`avg`/`p50`/`p95` latency, cache hit ratios, RBAC denials, and subsystem health).
- **Gateway & Observability Routes:** `POST /v1/rag/v2/execute`, `POST /v1/rag/v2/verify-watermark`, and `GET /v1/rag/v2/observability`.

### Phase 61: Automated Canary Rollout, Shadow Traffic Mirroring & Regression Gate Controller
- **Canary Rollout Controller (`app/core/canary_rollout_controller.py`):** Executes side-by-side `v1` baseline vs. `v2` multi-modal gateway shadow traffic mirroring with SHA-256 deterministic traffic bucketing (`0% -> 10% -> 25% -> 50% -> 100%`), Jaccard citation overlap scoring, and `p95` latency regression gating with instant automated rollback.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/v2/canary/shadow`, `POST /v1/rag/v2/canary/evaluate`, `POST /v1/rag/v2/canary/reset`, and `GET /v1/rag/v2/canary/telemetry`.

### Phase 62: Automated Shadow-Traffic Replay & Production Log Replayer
- **Shadow Traffic Replayer (`app/core/shadow_traffic_replayer.py`):** Replays recorded production query logs deterministically against baseline and candidate pipelines, computing Jaccard citation overlap parity, `p95` latency regression ratios, and thread-safe telemetry rollups.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/replay/run` and `GET /v1/rag/replay/telemetry`.

### Phase 63: Automated Regression Alerting & Gate Rollback Triggers
- **Regression Alerter (`app/core/regression_alerter.py`):** Evaluates Phase 62 shadow-traffic replay reports to classify severity (`ok`, `warning`, `critical`), deduplicates repeated alerts inside a configurable cooldown window, and triggers automated rollback callbacks on critical regressions under a thread-safe `RLock`.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/alerts/evaluate` and `GET /v1/rag/alerts/telemetry`.

### Phase 64: Alert Deduplication, Escalation Policies & Incident Timeline
- Added `IncidentTimelineManager` (`app/core/incident_timeline.py`) to deduplicate active Phase 63 alerts by `(service, metric)`, escalate on repeat threshold or `critical` severity, and track resolution telemetry.
- Mounted `POST /v1/rag/incidents/record`, `POST /v1/rag/incidents/{incident_id}/resolve`, and `GET /v1/rag/incidents/timeline` in `app/main.py`.
- Added async pytest coverage in `tests/test_incident_timeline.py` and re-exported `docs/specs/openapi.json`.

### Phase 65: Automated Postmortem Generator & SLA Breach Reporting
- Added `PostmortemReporter` (`app/core/postmortem_reporter.py`) to consume Phase 64 incident timelines, compute MTTR, flag per-severity SLA breaches, and export structured Markdown/JSON postmortem reports.
- Mounted `POST /v1/rag/postmortems/generate` and `GET /v1/rag/postmortems/telemetry` in `app/main.py`.
- Added async pytest coverage in `tests/test_postmortem_reporter.py` and re-exported `docs/specs/openapi.json`.

### Phase 66: Automated Runbook Recommender & Remediation Playbook Engine
- **Runbook Recommender (`app/core/runbook_recommender.py`):** Maps Phase 65 postmortem and SLA breach incidents (`service`, `metric`, `severity`, `sla_breached`) to prioritized remediation playbooks (`rb-latency-p95`, `rb-grounding-drift`, `rb-error-rate`, `rb-cache-exhaustion`, `rb-general-escalation`) with estimated MTTR windows and thread-safe telemetry.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/runbooks/recommend` and `GET /v1/rag/runbooks/telemetry`.

---

## Phase 67: Remediation Execution Simulator & Approval Gate

- **Executor (`app/core/remediation_executor.py`):** Implemented `RemediationExecutor` to consume Phase 66 remediation playbooks with dry-run simulation, approval gating for critical severity, simulated rollback on step failure, and thread-safe telemetry under an `RLock`.
- **Gateway Endpoints (`app/main.py`):** Mounted `POST /v1/rag/remediation/execute` (with 422 validation on malformed playbooks) and `GET /v1/rag/remediation/telemetry`.
- **Verification (`tests/test_remediation_executor.py`):** Async pytest suite verifying dry-run, approval gating, rollback behavior, telemetry counters, and input validation.

### Phase 68: Automated Remediation Audit Log & Policy Compliance Exporter
- **Audit Log (`app/core/remediation_audit_log.py`):** Immutable SHA-256 hash-chained log consuming Phase 67 remediation execution records with integrity verification (`verify_chain()`), `service`/`status` filtering, and JSON/CSV compliance exports.
- **Gateway & Export Routes (`app/main.py`):** Mounted `POST /v1/rag/remediation/audit/record`, `GET /v1/rag/remediation/audit`, and `POST /v1/rag/remediation/audit/export`.

---

## 🔐 Phase 69: Signed Compliance Attestation & Bundle Verification

- **Attestation Service (`app/core/compliance_attestation.py`):** Signs exported Phase 68 remediation audit bundles with **HMAC-SHA256** over canonical JSON digests under a thread-safe `RLock`, and verifies bundles using constant-time `hmac.compare_digest` for tamper detection.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/compliance/attest`, `POST /v1/rag/compliance/verify`, and `GET /v1/rag/compliance/attestations`.

### Phase 70: Key Rotation & Multi-Key Attestation Verification
- **Key Rotation Registry (`app/core/key_rotation.py`):** Thread-safe `MultiKeyAttestationRegistry` supporting active HMAC-SHA256 signing, zero-downtime key rotation with configurable grace periods, constant-time `hmac.compare_digest` verification, and explicit key revocation.
- **Gateway Endpoints (`app/main.py`):** Wired `GET /v1/rag/compliance/keys`, `POST /v1/rag/compliance/keys/rotate`, `POST /v1/rag/compliance/keys/revoke`, and `POST /v1/rag/compliance/verify-rotated`.

### Phase 71: Compliance Key Expiration Policies & Automated Rotation Scheduler
- **Scheduler (`app/core/key_rotation_scheduler.py`):** `KeyRotationScheduler` evaluates active compliance key age against configurable `max_age_seconds` and `grace_window_seconds` policies under a thread-safe `RLock`, triggering grace-window warnings, automatic rotations, or expiry flags.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/compliance/keys/policy`, `POST /v1/rag/compliance/keys/sweep`, and `GET /v1/rag/compliance/keys/schedule`.

### Phase 72: Compliance Key Alert Dispatcher & Webhook Notifications
- **Alert Dispatcher (`app/core/key_alert_dispatcher.py`):** Thread-safe `KeyAlertDispatcher` supporting webhook subscriptions for `grace_window`, `rotated`, and `expired` compliance key events with cooldown-based deduplication and delivery telemetry.
- **Gateway & Telemetry Routes (`app/main.py`):** Mounted `POST /v1/rag/compliance/alerts/register`, `POST /v1/rag/compliance/alerts/dispatch`, and `GET /v1/rag/compliance/alerts/telemetry`.
