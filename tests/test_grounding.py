"""Unit tests for P0.1 Zero-Hallucination Grounding Validator."""

import os

import cv2
import numpy as np

from src.database import ChronoDatabase
from src.grounding import validate_answer_grounding, validate_citation
from src.query_engine import answer_forensic_query


def _setup_test_db(tmpdir: str):
    db_path = os.path.join(tmpdir, "test_grounding.db")
    crop_path = os.path.join(tmpdir, "crop1.jpg")
    cv2.imwrite(crop_path, np.zeros((40, 40, 3), dtype=np.uint8))

    db = ChronoDatabase(db_path, chroma_dir=os.path.join(tmpdir, "chroma"))
    ev = {
        "reconciled_time": "2026-12-05T20:05:24",
        "raw_dvr_time": "2026-12-05T20:09:44",
        "offset_sec": 260.0,
        "entity_id": "Person_01",
        "event_type": "Person_Entered",
        "camera_id": "CAM_HALLWAY",
        "zone_id": "Hallway_B",
        "bbox": "(10, 20, 50, 90)",
        "crop_path": crop_path,
        "confidence": 0.92,
        "mode": "archive",
        "embedding": None,
    }
    db.insert_events([ev])
    return db, ev


def test_valid_citation_and_prose(tmp_path):
    db, ev = _setup_test_db(str(tmp_path))
    ok, msg = validate_citation(ev, db)
    assert ok, msg

    prose = "- `[20:05:24]` **Person_01** — `Person_Entered` at `CAM_HALLWAY`"
    res = validate_answer_grounding(prose, [ev], db)
    assert res["valid"] is True
    assert res["citation_validity_rate"] == 1.0
    assert len(res["verified_citations"]) == 1
    assert "20:05:24" in res["answer"]


def test_tampered_citation_and_hallucinated_timestamp_stripped(tmp_path):
    db, ev = _setup_test_db(str(tmp_path))
    bad_ev = dict(ev)
    bad_ev["bbox"] = "(999, 999, 1000, 1000)"

    prose = (
        "- `[20:05:24]` **Person_01** — `Person_Entered` at `CAM_HALLWAY`\n"
        "- `[23:59:59]` **Person_99** — Invented event at `CAM_MARS`"
    )
    res = validate_answer_grounding(prose, [ev, bad_ev], db)
    assert res["valid"] is False
    assert res["citation_validity_rate"] == 0.5
    assert len(res["verified_citations"]) == 1
    assert len(res["dropped_citations"]) == 1
    assert "23:59:59" not in res["answer"]
    assert "Person_99" not in res["answer"]
    assert "20:05:24" in res["answer"]


def test_nonsense_query_returns_no_evidence_found(tmp_path):
    db, _ = _setup_test_db(str(tmp_path))
    res = answer_forensic_query("What is the recipe for chocolate cake?", db)
    assert res["answer"] == "No evidence found."
    assert res["citations"] == []
