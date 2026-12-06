# ChronoSight — Incident Timeline Reconstruction from Disjoint DVRs

> **HackAP Hackathon (Campus Vision AI) — Problem 7**  
> Grounded Intelligence Across Live Feeds & Stored CCTV Archives  
> **Live Demo:** `https://hack4ap.streamlit.app/`

## Architecture

```
Disjoint DVR Clips / Live Feeds (352x288-480p, 3-8 FPS, ±5 min drift, color casts)
        │
        ▼
[Tier 1: Preprocessing & Degradation Harness] (src/preprocess.py, src/degrade.py)
  • Gray-World white balance + LAB/CLAHE normalization
  • Filename & container `creation_time` extraction + conflict detection
        │
        ▼
[Tier 2: Detection, Re-ID & Clock Solver] (src/tracker_reid.py, src/clock_solver.py, src/database.py)
  • YOLOv8n + ByteTrack + ResNet18 + HSV color-invariant Re-ID
  • Camera topology graph (config/topology.yaml) min/max transit validation
  • MAD outlier rejection + linear drift estimation (offset_sec, drift_ppm, uncertainty)
  • SQLite (events, clock_offsets) + ChromaDB cosine vector index
        │
        ▼
[Tier 3: Zero-Hallucination Query & Grounding] (src/query_engine.py, src/grounding.py, src/export.py)
  • LangChain + Ollama/Groq Text-to-SQL with offline deterministic SQL fallback
  • Read-only SQLite URI (`mode=ro`) + SQL injection guard
  • Post-generation Grounding Validator + SHA-256 Evidence ZIP & JSONL Audit Log
        │
        ▼
[Clients & Ops] Streamlit UI (app.py) • FastAPI Service (src/api.py) • Docker Compose
```

## How ChronoSight Solves the 4 Core Bottlenecks
1. **Desynchronized DVR Clocks (±5 min drift):** Cross-camera Re-ID transit anchors + MAD outlier-resistant regression recover per-camera `offset_sec` and `drift_ppm` relative to a master clock.
2. **2-Second Motion-Clip Gaps:** `cluster_within_camera_tracklets` stitches fragmented tracklets across short gaps using appearance cosine similarity and temporal proximity.
3. **Fluorescent Green vs. Tungsten Warm Color Casts:** `normalize_color_balance_gray_world` + Albumentations CLAHE normalize frames before ResNet18 + HSV spatial histogram extraction.
4. **LLM Hallucinations:** `src/grounding.py` verifies every cited `[Camera_ID, Reconciled_Time, BBox, Crop_Path]` against SQLite + disk and strips unverified timestamps/entities, returning `"No evidence found."` when zero rows match.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Run FastAPI + Streamlit via Docker Compose
```bash
docker compose up --build
```

### Run Tests & 5-Seed Benchmark
```bash
pytest tests/ -v
python scripts/run_benchmark.py
```

## 3-Minute Demo Script
1. **0:00–0:45 (Problem & Real CCTV Mode):** Show the top KPIs and Tab 1 *"Before vs. After"* cards proving raw drifted DVR clocks are out of order while ChronoSight restores exact chronology on real degraded CCTV footage (`people-detection.mp4`).
2. **0:45–1:45 (Zero-Hallucination Q&A + Voice):** In Tab 2, click *"Who was in hallway near door open?"* (or use Push-to-Talk mic), show the verified SQL-grounded answer, photo crops, and *"Read Verified Answer Aloud"*.
3. **1:45–2:30 (Live Feed & Evidence Export):** Open Tab 3 (*Simulated Live RTSP Replay* / *Webcam*) and download the SHA-256 Evidence ZIP from Tab 1.
4. **2:30–3:00 (Accuracy & PDF Compliance):** Show Tab 4 (*Accuracy Check + Citation Validity Rate*) and Tab 5 (*Problem 7 PDF Spec*).

## Known Limitations (Honest Assessment)
- **Topology & Transit Priors:** Clock-offset accuracy depends on at least one shared person or anchor event across cameras and reasonable transit bounds in `config/topology.yaml`.
- **Persistence:** Default deployment uses SQLite + ChromaDB; Postgres/pgvector + Alembic migrations are documented in `AUDIT.md` as a P2 extension rather than bundled in the lightweight cloud demo.
- **Voice Transcription:** `st.audio_input` transcription uses Groq Whisper (`GROQ_API_KEY`) or `SpeechRecognition` (requires internet when offline Whisper isn't used).
