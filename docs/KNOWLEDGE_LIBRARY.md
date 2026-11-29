# Knowledge Library (Ontology-first GraphRAG)

`/kg` turns a folder of documents into a **versioned, queryable knowledge base**: documents are parsed, grouped into families, ordered into
versions with a status lifecycle, chunked by section, indexed (BM25 + optional vectors), summarised into an **induced ontology**, and mined for a
**domain graph**. Questions are answered with temporal filters (latest, as of a date, history, diff) and cited as `[S1]` with version and effective dates.

The module is additive: `services/kg/*`, `views/kg_routes.py`, `templates/kg.html`. It adds no launch flags; `python run.py` serves `/kg`.

## Architecture

```
 folder ──watchdog(debounce)──┐        reconcile every KG_RECONCILE_INTERVAL_S
                              v
 SCAN ─> PARSE ─> LINEAGE ─> CHUNK ─> INDEX ─> ONTOLOGY ─> EXTRACT ─> GRAPH_SYNC
 CDC     parsers   families   section   FTS5 +   mine terms   schema-    Neo4j
 size/   + vision  versions   aware     vectors  LLM induce   guided     (optional)
 mtime   OCR       status                (opt.)  validate     entities
 sha256            tombstones                    version      relations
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
| Status lifecycle | Active, Superseded, Draft, Deprecated, Tombstoned, Duplicate (`lineage.resolve_family`) |
| Idempotent ingestion | deterministic ids (`ver_`, `sec_`, chunk sha1), upserts, unchanged files skipped; a second run is a no-op |
| Schema-guided extraction | `extract.py`: LLM JSON constrained to ontology class and property names; unknown types are rejected and logged |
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
Vision OCR is reported as its own `PARSE_OCR` line under PARSE. `ready_for_inference_eta_s` sums the stages up to EXTRACT; `total_eta_s` adds GRAPH_SYNC when Neo4j is configured.
Pending work comes from the running jobs, or from a size/mtime diff of the folder when idle. The response also carries `cpu_count` and free RAM (if `psutil` is installed).

## Troubleshooting

- **No LLM / ontology mode is heuristic**: the runner is unreachable or `KG_ENABLE_LLM=0`; retrieval still works (FTS + mined terms). Re-run when the model is back (full rebuild re-induces).
- **Images are skipped (`ocr_unavailable`)**: the active runner has no vision model; set `ENGINE_VISION_MODEL` or a runner-specific vision model.
- **No vectors**: `chromadb` / `langchain` missing or `KG_ENABLE_VECTORS=0`; INDEX shows SKIPPED. FTS5 + graph retrieval continue.
- **A file keeps failing**: see the `item_failed` event and `kg_files.error`; it is retried when the file changes or on a full run.
- **Neo4j "skipped"**: set `KG_NEO4J_URI` and `pip install neo4j`; the reason is returned by the sync endpoint.
- **Run stuck after a crash**: on startup runs left RUNNING are marked FAILED ("interrupted by restart") and an incremental run is enqueued.
- **Watcher misses events** (network drives): the reconcile loop catches them within `KG_RECONCILE_INTERVAL_S`.

## Tests

```
python -m pytest tests/test_kg_*.py -q
```

They use a fake LLM and fake OCR, no network, `KG_ENABLE_VECTORS=0`, and the temp storage dir from `tests/conftest.py`.
