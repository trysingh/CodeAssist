# Knowledge Library (Ontology-first GraphRAG)

`/kg` turns a folder of documents into a **versioned, queryable knowledge base**: documents are parsed, grouped into families, ordered into
versions with a status lifecycle, chunked by section, indexed (BM25 + optional vectors), summarised into an **induced ontology**, and mined for a
**domain graph**. Questions are answered with temporal filters (latest, as of a date, history, diff) and cited as `[S1]` with version and effective dates.

The module is additive: `services/kg/*`, `views/kg_routes.py`, `templates/kg.html`. It adds no launch flags; `python run.py` serves `/kg`.

## Architecture

```
 folder ──watchdog(debounce)──┐        reconcile every KG_RECONCILE_INTERVAL_S
                              v
 SCAN ─> PARSE ─> LINEAGE ─> CHUNK ─> INDEX ─> ONTOLOGY ─> EXTRACT ─> REFINE ─> GRAPH_SYNC
 CDC     parsers   families   section   FTS5 +   mine terms   schema-    rejections  Neo4j
 size/   + vision  versions   aware     vectors  LLM induce   guided     -> ontology (optional)
 mtime   OCR       status                (opt.)  validate     entities   refinement
 sha256            tombstones                    version      relations  + replay
   |        |         |          |         |         |            |
   v        v         v          v         v         v            v
 kg_files kg_versions kg_families kg_chunks(+fts) kg_ontology_versions kg_entities kg_relations kg_mentions
            (one SQLite file: <storage_dir>/knowledge_library.db, WAL)

 every stage = kg_jobs row, every item = kg_tasks row, every action = kg_events row (+ services.action_log phase KG_<STAGE>)

 question ─> route (regex, LLM only if ambiguous) ─> FTS5 BM25 ┐
                                                     vectors   ├─ RRF (k=60) ─> authority boost ─> <=8 chunks ─> cited answer
                                                     entity graph (1-2 hops, valid-time) ┤
                                                     ontology class expansion ┘     (version filter is pushed into SQL)
```

"Ready for graph inferencing" = an ontology is published and every Active version has been extracted (`ready_for_inference` in the status API).
With the LLM disabled there is nothing to extract, so a published (heuristic) ontology is enough.

### What is reused from CodeAssist

| Need | Reused component |
| --- | --- |
| LLM text / JSON | `services.model_calls.ask_text / ask_json` (via `services/kg/llm.py`, imported lazily) |
| Vision OCR | `services.vision.vision_chat / image_message / vision_available` (the selected runner's vision model) |
| Vectors | `services.vector_store.VectorStoreService` (collection `repo_kg_<library_id>`; one pseudo file `kg/<version_id>` per version) |
| Activity log | `services.action_log.log_action(phase="KG_<STAGE>", agent="kg")` |
| Settings | `config.settings` (`storage_dir`, `chunk_size`, `chunk_overlap`) |
| File watching | `watchdog` Observer, but events are pushed to the loop with `call_soon_threadsafe` and debounced there |

## Glossary mapping

| Term | Where it lives |
| --- | --- |
| CDC (change data capture) | SCAN compares `(size, mtime)` then `sha256`; added / modified / deleted / restored files; watcher + periodic reconcile |
| Layout-aware parsing | `parsers.py`: headings to sections, docx tables flattened to `\| a \| b \|`, PDF page sections, HTML h1-h6, vision OCR keeps headings/tables/boxes |
| Lineage and hashing | `lineage.py`: `content_hash` (bytes), `text_hash` (normalised text), MinHash of word shingles |
| Semantic chunking | `chunker.py`: never crosses section borders, paragraph then sentence splits, heading path per chunk, deterministic ids |
| Temporal tagging | `effective_from/to`, `published_date`, `valid_from/valid_to`, extracted from "Effective", "Last updated", file names, metadata |
| Family grouping rules | Identical normalised titles always merge (any folder). Otherwise, in one folder, titles merge only if their numeric token sequences are identical (section numbers like `2.1` vs `2.2` are identity, not versions; version tokens, dates and "final/draft" are already stripped) and the text part (numbers removed) has similarity >= `ENGINE_KG_FAMILY_TITLE_THRESHOLD`, measured against the cluster's first (leader) title, so there is no transitive chaining. Near-duplicate content (MinHash LSH) merges at `ENGINE_KG_NEAR_DUP_THRESHOLD`, or at >= 0.95 when both titles carry different numbers. |
| Family re-grouping | Grouping rules carry a lineage version (`lineage_version` in the library's `settings_json`). After upgrading, the next run (even incremental) re-groups families automatically, once; every `mode=full` run does it too. Old family ids are kept where a new group holds the majority of an old family, others get new ids, statuses are re-resolved (Superseded may revert to Active, relation validity is reopened), and each split emits a `family_split` event plus a summary. |
| Status lifecycle | Active, Superseded, Draft, Deprecated, Tombstoned, Duplicate (`lineage.resolve_family`) |
| Idempotent ingestion | deterministic ids (`ver_`, `sec_`, chunk sha1), upserts, unchanged files skipped; a second run is a no-op |
| Schema-guided extraction | `extract.py`: LLM JSON constrained to ontology class and property names; rejected items are logged **and persisted** in `kg_rejections` (see Rejections and REFINE) |
| Entity resolution | canonical key `(class, normalised name)` plus synonym match; entity id is a stable hash |
| Provenance (MENTIONED_IN) | `kg_mentions(entity, chunk, version)`; every relation also stores its `chunk_id` and `version_id` |
| Lexical vs domain graph | lexical: Family / Version / Section / Chunk (+ SUPERSEDES); domain: induced classes, entities, relations |
| SHACL | `serialize.to_shacl`: DocumentVersion must carry `status`, `version_label`, `effective_from`; per-class datatype shapes |
| Bi-temporal | valid time = `effective_from/to` (what the document says); transaction time = `ingested_at`, `valid_from/valid_to` (what the system knew) |
| SUPERSEDES chains | `superseded_by` on versions; `(new)-[:SUPERSEDES]->(old)` in Neo4j |
| Tombstoning | deleted files keep their rows (`Tombstoned`, `valid_to` set); vectors removed; relations get `valid_to`; nothing is physically deleted |
| Incremental mutation | only new/changed versions are parsed, chunked, sampled and extracted; the ontology only grows (classes are deprecated, never removed) |
| Hybrid BM25 + vector + graph | `query.py`: FTS5 `bm25()`, optional Chroma, entity anchoring, ontology expansion |
| Version-filtered traversal | the version predicate is part of the SQL; graph hops filter relations by valid time |
| RRF | reciprocal rank fusion (k=60) then an authority boost (Active 1.25, Superseded 1.0, other 0.85) |
| Temporal citations | `[S1] title · v2.0 · Active · effective 2024-06-01-present · path#heading` |

Deferred: Leiden community detection / global summaries, cross-encoder reranking, Text2Cypher, RBAC and per-document ACLs, cross-library queries.

## Ontology: RDFS/OWL vs LPG

Both are emitted from the same model. **OWL/RDFS Turtle is the canonical ontology contract** (portable, reasoner-friendly: `owl:Class`, `rdfs:subClassOf`,
`skos:altLabel`, `owl:TransitiveProperty`, `xsd` ranges). **LPG/Cypher is the operational projection** for Neo4j (uniqueness constraints per class label,
`:OntologyClass` / `:OntologyProperty` meta-nodes with `SUBCLASS_OF`, `DOMAIN`, `RANGE`). SHACL shapes validate instance data. JSON-LD and plain JSON are also served.

Induction: mine candidate terms (headings, Title-Case n-grams, ACRONYMS, "X is a Y", "types of X"; TF-IDF-ish) -> stratified sample of Active chunks -> LLM
proposals in batches of 5 -> consolidate (plural/synonym/difflib merge, support counts, drop singletons unless the sample is small) -> validate
(cycles, dangling references, naming, core layer untouched, depth <= 6) -> version bump (new = MINOR, description/synonym change = PATCH, removal/rename = MAJOR on full rebuild only)
-> publish. Without an LLM a **heuristic** ontology is built from mined terms (`stats.mode = "heuristic"`).

## Rejections and REFINE

EXTRACT rejects relations whose subject/object classes do not fit the property's domain/range (or whose predicate / endpoints are unknown) and entities with an
unknown class. Instead of only logging them, every rejection is stored in `kg_rejections` (`kind` relation|entity, names, entity ids and classes when known,
`predicate`, `proposed_class`, `chunk_id`, `confidence`, `reason`, `ontology_version`, `source` extract|event_import). The id is deterministic
(`rej_` + hash of library, kind, names, predicate, version), so re-imports and re-extractions are idempotent; re-extracting a version replaces its rejections.

**Lifecycle (`status`)**: `pending` (stored) -> `fallback` (a `RELATED_TO` edge exists: `kg_relations.origin='fallback'`, `asserted_predicate=<original predicate>`,
confidence x0.5; only when `ENGINE_KG_REJECTED_AS_RELATED_TO` is on and both entities exist) -> `applied` (the ontology was refined and the fact is now a real
relation with `origin='refine'`, or the entity was created; the fallback edge is deleted) | `review` (needs a human: invalid proposal, unresolvable) | `dismissed` (UI/API; the fallback edge is deleted).
Query graph expansion ranks fallback neighbours at half weight and shows `-RELATED_TO-> ... (asserted: MEASURES; fallback, weight x0.5)` in the trace.

**Backfill**: rejections logged before this table existed are imported once per library from `kg_events` (`rejected` events; names containing ` -` are handled by
anchoring on ` -UPPER_SNAKE-> `), flagged in `kg_meta` (`rejections_backfilled:<library>`). Entities are resolved by normalized name (preferring one mentioned in that
version), `chunk_id` = a chunk mentioning both entities, else the subject's, else NULL; `confidence` 0.5; `source='event_import'`; unresolvable relations stay with NULL ids
in `review` (and are retried by replay). It runs on service start (after the schema migration to `user_version` 3) and again on the first REFINE if it did not complete.

**REFINE stage** (after EXTRACT, before GRAPH_SYNC; SKIPPED when there are no `pending`/`fallback` rejections; `services/kg/refine.py`):
1. replay the current ontology over the open rejections (same `is_a` domain/range check as EXTRACT, `extract.relation_fits`);
2. group relation rejections by `(predicate, subject_class, object_class)` and entity rejections by normalized proposed class; `support` = rows, `docs` = distinct families;
3. patterns with `support >= ENGINE_KG_REFINE_MIN_SUPPORT` and `docs >= ENGINE_KG_REFINE_MIN_DOCS` get a proposal: **deterministic** - widen the property's domain/range to the
   lowest common ancestor of the current bound and the offending class when that is not the root `Entity`; otherwise (LLM enabled) one constrained JSON call per batch of
   <= 8 patterns choosing `widen_to_existing_class`, `new_parent_class`, `new_subproperty` or `keep_fallback` (entities: `map_to_existing_class`, `new_class`, `keep_fallback`), with
   evidence sentences from the chunks. Entity patterns without an LLM become a new class under `Entity`. Choices are validated strictly (existing classes, names, coverage of the offending
   classes, never `Entity`, exactly one option); `keep_fallback` is remembered so the pattern is not asked again;
4. proposals are applied one by one to a copy of the latest ontology and checked with `ontology.validate`; fatal issues discard that proposal (its rows -> `review`, event `refine_review`);
   the accepted ones are published as one **MINOR** version whose `diff_json` has a `refinements` list (pattern, support, docs, action, evidence `rej_ids`); events `refine_proposal`, `refine_applied`;
5. replay again with the new ontology (no LLM): passing relations are inserted (original chunk, confidence and validity), fallback edges removed, entity rejections create the entity + mention;
   unresolved rows of eligible patterns -> `review`; below-threshold rows stay `pending`/`fallback`.

REFINE is idempotent: a second run finds nothing to change and makes no LLM call. A `mode=full` run rebuilds the ontology from scratch and drops refinements; extraction then re-creates the rejections.

**Applying this to a library with a run in progress**: let the run finish (the old code only logged rejections), deploy, restart. Startup migrates the DB to `user_version` 3 and backfills the
rejection events into `kg_rejections` (with fallback edges). Then press "Refine now" / `POST .../refine`, or just let the next run do it (REFINE runs after EXTRACT).

## Vision-LLM OCR

Images (`png jpg tif bmp gif webp`) and scanned PDF pages (a page with fewer than 30 characters of text) are **read by the vision model of the selected runner**, not by
Tesseract. Nothing extra needs installing: the pipeline calls `vision_chat("KG_OCR")` with a prompt that preserves layout, headings, tables as markdown and
box/callout regions as separate blocks. The model is `ENGINE_VISION_MODEL` if set, else the runner's own vision model (`CF_VISION_MODEL`, `AISTUDIO_VISION_MODEL`, ...),
else the chat model. OCR is async, runs under the LLM concurrency limit with retries, and PDF pages are rendered with `pypdfium2` (capped by `KG_OCR_MAX_PDF_PAGES`).
If the runner has no vision capability or `KG_OCR_ENABLED=0`, the file is skipped with an `ocr_unavailable` event (`kg_files.error = needs_ocr`) and retried once OCR works.

## Configuration

Settings live in the central `config/settings.py` (`EngineSettings.kg_*`). The canonical names are `ENGINE_KG_*`; the legacy `KG_*` names are still accepted as aliases (`ENGINE_KG_*` wins if both are set). They are also read from `.env`, except when `ENGINE_IGNORE_DOTENV` is set (as in the tests), which now applies to the Knowledge Library too. `services.kg.config.KGSettings` reads these values when instantiated; constructor keyword arguments override them.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGINE_KG_DB_NAME` | `knowledge_library.db` | SQLite file under the engine storage dir |
| `ENGINE_KG_MAX_PARSE_WORKERS` | 4 | parallel parse / hash workers |
| `ENGINE_KG_MAX_LLM_CONCURRENCY` | 2 | concurrent LLM and vision calls |
| `ENGINE_KG_ONTOLOGY_SAMPLE_CHUNKS` | 40 | chunks sampled for induction |
| `ENGINE_KG_EXTRACT_MAX_CHUNKS_PER_DOC` | 25 | chunks per version sent to extraction |
| `ENGINE_KG_NEAR_DUP_THRESHOLD` | 0.80 | estimated shingle Jaccard for same family |
| `ENGINE_KG_FAMILY_TITLE_THRESHOLD` | 0.85 | normalised title similarity for same family |
| `ENGINE_KG_WATCH_DEBOUNCE_S` | 3.0 | quiet period before a watcher-triggered run |
| `ENGINE_KG_RECONCILE_INTERVAL_S` | 300 | periodic disk-vs-index check (0 = off) |
| `ENGINE_KG_NEO4J_URI` / `_USER` / `_PASSWORD` / `_DATABASE` | empty / neo4j / empty / neo4j | optional Neo4j projection |
| `ENGINE_KG_ENABLE_VECTORS` | true | embed chunks into Chroma (FTS + graph work without) |
| `ENGINE_KG_ENABLE_LLM` | true | false = heuristic ontology, no extraction, extractive answers |
| `ENGINE_KG_OCR_ENABLED` | true | vision-LLM OCR of images and scanned PDF pages |
| `ENGINE_KG_OCR_MAX_PDF_PAGES` | 20 | scanned pages OCRed per PDF |
| `ENGINE_KG_REJECTED_AS_RELATED_TO` | true | keep a rejected relation (both entities known) as a `RELATED_TO` fallback edge (weight x0.5) until it is applied properly |
| `ENGINE_KG_REFINE_MIN_SUPPORT` | 5 | REFINE: rejections per pattern before the ontology is changed |
| `ENGINE_KG_REFINE_MIN_DOCS` | 3 | REFINE: distinct document families per pattern |

## API

| Method and path | Purpose |
| --- | --- |
| `GET /kg` | the UI |
| `POST /api/v1/kg/libraries` `{name, root_path, watch, run}` | create (400 if the path is not a directory, 409 if already registered) |
| `GET /api/v1/kg/libraries`, `GET .../{id}`, `DELETE .../{id}` | list, status (counts, ontology version, current run + jobs, ETA, `ready_for_inference`), soft delete |
| `POST .../{id}/runs` `{mode: incremental\|full}`, `GET .../{id}/runs`, `GET /api/v1/kg/runs/{run_id}`, `POST /api/v1/kg/runs/{run_id}/cancel` | runs and jobs |
| `GET .../{id}/estimate`, `GET .../{id}/events?after=&limit=&level=` | ETA model, event polling |
| `GET .../{id}/ontology?format=json\|ttl\|jsonld\|cypher\|shacl&version=`, `GET .../ontology/versions` | ontology |
| `GET .../{id}/families` | family -> ordered versions with status |
| `POST .../{id}/refine` | run only REFINE (+ GRAPH_SYNC when Neo4j is configured); coalesced into a follow-up run if a run is active |
| `GET .../{id}/rejections?status=&limit=`, `GET .../{id}/rejections/summary`, `POST .../{id}/rejections/{rej_id}/dismiss` | rejections (status pending\|fallback\|applied\|review\|dismissed), patterns with support / docs / status, dismiss (drops the fallback edge); library status counts carry `rejections_by_status` |
| `POST .../{id}/query` `{question, as_of}` | `{answer, route, citations, trace}` |
| `POST .../{id}/neo4j/sync` | push to Neo4j (`{"status":"skipped"}` when not configured) |

## Neo4j Desktop setup (optional)

1. Create a local DBMS in Neo4j Desktop (5.x or 2025.x), set a password, start it, and note the Bolt port (default 7687).
2. `pip install neo4j`
3. Set `KG_NEO4J_URI=neo4j://localhost:7687`, `KG_NEO4J_USER=neo4j`, `KG_NEO4J_PASSWORD=...` (and `KG_NEO4J_DATABASE` if not `neo4j`) in `.env`, restart.
4. GRAPH_SYNC then runs after every run, or press "Sync Neo4j". Everything is `MERGE`, so repeating it is harmless.

## ETA model

`kg_meter` keeps, per stage, cumulative items / bytes / seconds / LLM calls and **EWMA** (alpha 0.3) of seconds per item and LLM latency. `estimate` reports per stage
`{pending_items, rate, eta_s, basis}`; `basis` is `measured` once the stage has run, else `default`. Defaults: parse 2 MB/s of text, PDFs 1.5 s per 50 KB, embeddings 0.15 s/chunk,
LLM 6 s/call (replaced by one cached "Reply OK" round trip when the LLM is reachable), vision OCR 12 s/image. LLM stages: `ceil(chunks / 5) * latency / KG_MAX_LLM_CONCURRENCY`.
Vision OCR is reported as its own `PARSE_OCR` line under PARSE. `ready_for_inference_eta_s` sums the stages up to REFINE; `total_eta_s` adds GRAPH_SYNC when Neo4j is configured.
Pending work comes from the running jobs, or from a size/mtime diff of the folder when idle. The response also carries `cpu_count` and free RAM (if `psutil` is installed).

## Troubleshooting

- **No LLM / ontology mode is heuristic**: the runner is unreachable or `KG_ENABLE_LLM=0`; retrieval still works (FTS + mined terms). Re-run when the model is back (full rebuild re-induces).
- **Images are skipped (`ocr_unavailable`)**: the active runner has no vision model; set `ENGINE_VISION_MODEL` or a runner-specific vision model.
- **No vectors**: `chromadb` / `langchain` missing or `KG_ENABLE_VECTORS=0`; INDEX shows SKIPPED. FTS5 + graph retrieval continue.
- **A file keeps failing**: see the `item_failed` event and `kg_files.error`; it is retried when the file changes or on a full run.
- **Neo4j "skipped"**: set `KG_NEO4J_URI` and `pip install neo4j`; the reason is returned by the sync endpoint.
- **Run stuck after a crash**: on startup runs left RUNNING are marked FAILED ("interrupted by restart") and an incremental run is enqueued.
- **`database is locked` (stage failed in CHUNK/PARSE)**: caused by many short-lived connections writing at once while the old FTS table (`chunk_id UNINDEXED`) made every chunk insert delete via a full FTS scan, so write transactions ran long and exceeded the 30 s busy timeout. Fixed: FTS rows are keyed by `kg_chunks.rowid` (schema v2, `PRAGMA user_version`; old DBs are rebuilt automatically on startup, logged by `coderag.kg.store`), all writes go through one per-database-file writer lock with `BEGIN IMMEDIATE` and batched `executemany`, locked/busy errors are retried 5x (0.2-3 s backoff, warning logged), and job/progress/task/event bookkeeping writes are best-effort and never fail a stage. If it still appears, check for another process holding the DB (antivirus/backup/sync tools on the storage folder, a second app instance).
- **Where is the DB?** `<storage_dir>/knowledge_library.db`. `storage_dir` is `ENGINE_STORAGE_DIR` if set, otherwise `.engine_storage` under `PROJECT_ROOT`, which resolves to `config/.engine_storage` on the affected install. Set `ENGINE_STORAGE_DIR` to pin it (use a local disk, not a network/synced folder).
- **Re-running after a failed stage**: just start a new run. SCAN skips unchanged files, PARSE/LINEAGE find nothing new, and CHUNK only processes versions that have no chunks yet, so work resumes from the failed stage.
- **Watcher misses events** (network drives): the reconcile loop catches them within `KG_RECONCILE_INTERVAL_S`.

## Tests

```
python -m pytest tests/test_kg_*.py -q
```

They use a fake LLM and fake OCR, no network, `KG_ENABLE_VECTORS=0`, and the temp storage dir from `tests/conftest.py`.
