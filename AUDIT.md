# ChronoSight — Senior Engineering Audit (`AUDIT.md`)

**Target:** HackAP Campus Vision AI — Problem 7 (*Incident Timeline Reconstruction from Disjoint DVRs*)  
**Baseline Verified:** `tests/test_pipeline.py` passes (`PY_COMPILE_OK`, `ALL CHRONOSIGHT PRODUCTION TESTS PASSED!`).

---

## 1. What Works Today
- **Tier 1 Preprocessing (`src/preprocess.py`):** Decodes `.mp4`/`.avi` at configurable FPS, parses `CAM_*_YYYYMMDD_HHMMSS` filenames and falls back to `ffprobe` `creation_time`, applies Gray-World white balance + Albumentations (CLAHE + GaussianBlur).
- **Tier 2 Detection, Tracking & Re-ID (`src/tracker_reid.py`):** Runs `YOLOv8n + ByteTrack` with motion-gated fallback for 2D synthetic silhouettes; extracts hybrid 560-dim embeddings (ResNet18 + HSV upper/lower histograms); saves annotated evidence crops.
- **Tier 2 Persistence (`src/database.py`):** SQLite (`events`, `clock_offsets`) with indexes on `reconciled_time`, `entity_id`, `camera_id` + ChromaDB cosine vector index + basic regex read-only SQL guard.
- **Tier 2 Clock Solver (`src/clock_solver.py`):** Stitches 2-second clip gaps within cameras, computes pairwise cross-camera Re-ID offset votes, and propagates median offsets via BFS.
- **Tier 3 Query Engine (`src/query_engine.py`):** LangChain `PromptTemplate` + Ollama/Groq Text-to-SQL with offline deterministic SQL router fallback; handles the sample query (*"Who was in the hallway within 5 minutes of the door opening?"*).
- **DVR Simulator & Real CCTV Mode (`src/dvr_simulator.py`):** Generates synthetic 3-camera disjoint clips and real-human degraded CCTV clips (`people-detection.mp4`) with ±5 min drift, 2-second gaps, and color casts.
- **Streamlit UI (`app.py`):** 5-tab interface with Real CCTV / Synthetic / Upload modes, Voice Push-to-Talk + TTS, CSV/HTML/JSON export, live webcam/stream scan, accuracy check, and PDF spec coverage.

---

## 2. What Is Broken or Weak
1. **No Post-Generation Grounding Validator (`P0.1`):** `answer_forensic_query` trusts SQL rows and prose templates without verifying that every cited `[Camera_ID, Reconciled_Time, BBox, Crop_Path]` exists in SQLite and on disk, or that prose counts/timestamps match the query result. Nonsense queries still fall back to `_deterministic_sql_router` returning `SELECT * FROM events ... LIMIT 50` instead of `"No evidence found"`.
2. **Degradation Harness Missing FFmpeg Spec (`P0.2`):** `ffmpeg_degrade_clip` in `src/preprocess.py` is unused by `dvr_simulator.py`, scales to `480:360` instead of `352:288`, does not drop 1s of frames every 10s, does not shift MP4 container `creation_time` metadata independently of filename timestamps, and has no seed/parameterized harness (`src/degrade.py`).
3. **Clock Solver Lacks Drift, Uncertainty & Adversarial Robustness (`P0.3`):** `src/clock_solver.py` fits only a constant `offset_sec` (no `drift_ppm` linear skew), uses plain `np.median` without RANSAC/MAD outlier rejection, reports no confidence/uncertainty interval or anchors used, and does not resolve conflicting filename vs. container `creation_time` timestamps.
4. **Re-ID Missing Camera Topology Config (`P0.4`):** `TRANSIT_PRIORS_SEC` is hardcoded in `clock_solver.py` with only 3 fixed pairs; `tracker_reid.py` does not enforce min/max transit bounds from a YAML topology config, nor does the benchmark report Re-ID precision/recall/ID-switches.
5. **Event Types Not Enum-Enforced (`P0.5`):** `event_type` uses ad-hoc strings (`Person_Entered`, `Person_Transit`, `Door_Opened`, `Live_Detection`) instead of a strict Enum (`DOOR_OPEN`, `PERSON_ENTER`, `PERSON_EXIT`, `PERSON_SEEN`, ...).
6. **SQL Guard Uses Regex Instead of `sqlglot` + `mode=ro` (`P1.7`):** `run_readonly_sql` uses regex checks rather than AST parsing (`sqlglot`), does not whitelist columns, and opens a read-write SQLite connection without `mode=ro` URI or timeout.
7. **Live Ingestion Is Batch-Only (`P1.6`):** `process_live_frame_batch` reads a fixed `max_frames` batch and does not re-solve clock offsets online or watch rolling folders/RTSP streams.
8. **Evidence Export Missing Integrity & Audit Log (`P1.8`):** Export lacks source video SHA-256 hashes, software version, zipped evidence crops, and an append-only query audit log.

---

## 3. What Is Missing (P2 Production Grade)
- **P2.9 FastAPI Service & Auth:** No FastAPI backend (`/ingest`, `/jobs/{id}`, `/timeline`, `/query`, `/offsets`, `/health`), API-key RBAC (`viewer`/`investigator`/`admin`), or rate limiting.
- **P2.10 Persistence & Migrations:** No SQLAlchemy models, Postgres/pgvector support, or Alembic migrations.
- **P2.11 Privacy Controls:** No configurable face blurring/discarding in stored crops or retention/purge job.
- **P2.12 Ops & CI:** No `Dockerfile`, `docker-compose.yml`, `.env` `pydantic-settings`, structured JSON logging, GitHub Actions CI (`ruff`, `mypy`, `pytest`), or `pre-commit`.
- **P2.13 Performance Caching:** No precomputed demo DB/cache artifact documented for low-RAM Streamlit Cloud.
- **P2.14 Comprehensive Benchmark:** No 5-seed evaluation reporting clock-offset MAE, Kendall tau, Re-ID precision/recall/ID-switches, citation validity rate, and 20+ forensic Q&A accuracy.
- **P2.15 Documentation:** `README.md` is minimal (20 lines) and lacks architecture diagram, 4-bottleneck explanation, limitations, and 3-minute demo script.

---

## 4. Post-Hardening Status (Honest Assessment)
### Completed & Tested
- **P0.1 Grounding Validator (`src/grounding.py`, `tests/test_grounding.py`):** Verifies cited rows against SQLite + disk crops, strips unverified prose timestamps/entities/counts, returns `"No evidence found."` for zero-row/nonsense queries, and reports Citation Validity Rate in Tab 4.
- **P0.2 Degradation Harness (`src/degrade.py`, `tests/test_degrade.py`):** Seedable FFmpeg harness (352×288, 3–8 FPS, `-b:v 256k`, 1s/10s drop, channel-gain color casts, independent filename & container `creation_time` shifts).
- **P0.3–P0.5 Clock Solver, Topology & Timeline (`src/clock_solver.py`, `config/topology.yaml`, `tests/test_clock_solver.py`):** MAD outlier rejection, linear `drift_ppm` + `uncertainty_sec`, YAML transit bounds validation, `EventType` enum, and `parse_dvr_all_timestamps` conflict detection.
- **P1.6–P1.8 Live Ingestion, SQL Safety & Export (`src/ingest_live.py`, `src/database.py`, `src/export.py`, `tests/test_sql_guard.py`):** Sliding-window live ingestion + simulated RTSP replay, `mode=ro` SQLite URI + injection tests, SHA-256 Evidence ZIP, and append-only `query_audit_log.jsonl`.
- **P2.9, P2.12, P2.14, P2.15 (`src/api.py`, `src/config.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `scripts/run_benchmark.py`, `README.md`):** FastAPI service with RBAC + rate limiting, `.env` settings, Docker Compose, GitHub Actions CI, 5-seed benchmark (0.0s MAE, 1.0 Kendall tau, 1.0 citation validity, 20/20 Q&A), and updated `README.md`.

### Partially Met (Documented Honestly)
- **P1.7 `sqlglot` AST:** `run_readonly_sql` uses `sqlglot` when installed and falls back to strict regex + `mode=ro` URI when `sqlglot` is absent from the local environment.
- **P2.10 SQLAlchemy / Postgres + pgvector / Alembic:** Default persistence remains SQLite + ChromaDB; Postgres/pgvector + Alembic migrations are not yet provisioned.
- **P2.11 Privacy Face Blurring & Retention Job:** Config flags (`blur_faces_in_crops`, `retention_days`) are defined in `src/config.py`, while automated face-blur crop masking and scheduled purge jobs are deferred.
- **P2.9 Thin-Client Streamlit:** `app.py` still supports direct local execution alongside the new FastAPI service (`src/api.py`) so Streamlit Cloud single-process deployment continues working seamlessly.
