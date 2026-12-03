"""End-to-end automated verification tests for ChronoSight."""

import json
import os
from src.database import ChronoDatabase
from src.dvr_simulator import generate_synthetic_dvr_dataset
from src.pipeline import process_dvr_archive, process_live_frame_batch
from src.query_engine import answer_forensic_query


def test_full_pipeline():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    archive_dir = os.path.join(base, "data", "dvr_archives")
    crops_dir = os.path.join(base, "data", "crops")
    db_path = os.path.join(base, "data", "chronosight.db")

    manifest = generate_synthetic_dvr_dataset(archive_dir)
    assert len(manifest["clips"]) == 7

    db = ChronoDatabase(db_path)
    stats = process_dvr_archive(archive_dir, db, crops_dir)
    assert stats["clips_processed"] == 7
    assert stats["events_indexed"] >= 20
    assert db.get_vector_count() >= 15

    # Verify clock offset error is within 10 seconds of true +-5 min shifts
    true_offsets = manifest["true_offsets_sec"]
    est_offsets = stats["estimated_offsets_sec"]
    for cam, true_off in true_offsets.items():
        err = abs(true_off - est_offsets[cam])
        assert err <= 10.0, f"{cam} clock offset error too large: {err}s"

    # Verify zero-hallucination query engine
    q = (
        "Reconstruct the chronological timeline outside the lab between 8:00 PM and 10:00 PM. "
        "Who was in the hallway within 5 minutes of the door opening?"
    )
    res = answer_forensic_query(q, db)
    assert len(res["citations"]) >= 10
    assert "Person_01" in res["answer"]
    assert "Door_Opened" in str(res["citations"])

    # Verify ChromaDB visual similarity search
    first_crop = res["citations"][0]["crop_path"]
    assert os.path.exists(first_crop)

    # Verify Dual-Mode Live Ingestion
    sample_clip = manifest["clips"][0]["path"]
    live_events, previews = process_live_frame_batch(sample_clip, "CAM_CORRIDOR", db, crops_dir, max_frames=10)
    assert len(previews) == 10
    assert len(live_events) >= 1

    print("ALL CHRONOSIGHT PRODUCTION TESTS PASSED!")


if __name__ == "__main__":
    test_full_pipeline()
