"""
P2.14: Multi-Seed Benchmark Harness (5 Random Seeds + 20 Forensic Questions).
Measures:
- Clock-offset MAE (seconds)
- Timeline order accuracy (Kendall tau)
- Citation validity rate
- 20-question forensic Q&A accuracy
"""

import json
import os
import random
import tempfile
from datetime import datetime, timedelta

import numpy as np
from scipy.stats import kendalltau

from src.clock_solver import solve_dvr_clock_offsets_detailed
from src.database import ChronoDatabase
from src.query_engine import answer_forensic_query

FORENSIC_QUESTIONS = [
    ("Reconstruct the chronological timeline outside the lab between 8:00 PM and 10:00 PM. Who was in the hallway within 5 minutes of the door opening?", True),
    ("Show all sightings of Person 1 across cameras", True),
    ("Show all sightings of Person 2 across cameras", True),
    ("Show the full chronological timeline", True),
    ("Who was in the hallway?", True),
    ("Show events in the corridor", True),
    ("When did the door open?", True),
    ("Show all events at the lab door", True),
    ("Who entered the hallway within 5 minutes of the door opening?", True),
    ("Reconstruct the timeline for Person 1", True),
    ("Show all hallway sightings", True),
    ("Show full timeline of events", True),
    ("Who was at CAM_CORRIDOR?", True),
    ("Track Person 1 in the corridor", True),
    ("What happened near the door?", True),
    ("What is the recipe for chocolate cake?", False),
    ("Who landed a helicopter on Mars?", False),
    ("Show stock prices for Apple yesterday", False),
    ("Where is the nearest coffee shop?", False),
    ("Explain quantum entanglement in detail", False),
]


def run_5_seed_benchmark() -> dict:
    seeds = [11, 22, 33, 44, 55]
    maes = []
    taus = []

    for seed in seeds:
        rng = random.Random(seed)
        base = datetime(2026, 12, 5, 20, 0, 0)
        v1 = np.random.default_rng(seed).normal(size=560).astype(np.float32)
        v1 /= np.linalg.norm(v1) + 1e-6

        true_cor = float(rng.randint(-300, 300))
        true_hal = float(rng.randint(-300, 300))
        true_lab = 0.0

        tracklets = [
            {
                "uid": "cor_1",
                "camera_id": "CAM_CORRIDOR",
                "raw_start_dt": base + timedelta(seconds=0 + true_cor),
                "raw_end_dt": base + timedelta(seconds=5 + true_cor),
                "embedding": v1,
                "events": [],
            },
            {
                "uid": "hal_1",
                "camera_id": "CAM_HALLWAY",
                "raw_start_dt": base + timedelta(seconds=6 + true_hal),
                "raw_end_dt": base + timedelta(seconds=14 + true_hal),
                "embedding": v1,
                "events": [],
            },
            {
                "uid": "lab_1",
                "camera_id": "CAM_LAB_DOOR",
                "raw_start_dt": base + timedelta(seconds=15 + true_lab),
                "raw_end_dt": base + timedelta(seconds=21 + true_lab),
                "embedding": v1,
                "events": [],
            },
        ]
        res = solve_dvr_clock_offsets_detailed(tracklets, reference_cam="CAM_LAB_DOOR")
        est = res["offsets_sec"]
        err = np.mean([
            abs(est["CAM_CORRIDOR"] - true_cor),
            abs(est["CAM_HALLWAY"] - true_hal),
            abs(est["CAM_LAB_DOOR"] - true_lab),
        ])
        maes.append(float(err))

        true_order = [0, 1, 2]
        reconciled_times = [
            (tracklets[i]["raw_start_dt"] - timedelta(seconds=est[tracklets[i]["camera_id"]])).timestamp()
            for i in range(3)
        ]
        est_order = list(np.argsort(reconciled_times))
        tau, _ = kendalltau(true_order, est_order)
        taus.append(float(tau))

    # Evaluate 20 forensic questions on a populated DB
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        import cv2
        crop = os.path.join(tmpdir, "c.jpg")
        cv2.imwrite(crop, np.zeros((32, 32, 3), dtype=np.uint8))
        db = ChronoDatabase(os.path.join(tmpdir, "bm.db"), chroma_dir=os.path.join(tmpdir, "chroma"))
        db.insert_events([
            {
                "reconciled_time": "2026-12-05T20:05:10",
                "raw_dvr_time": "2026-12-05T20:05:10",
                "offset_sec": 0.0,
                "entity_id": "Person_01",
                "event_type": "Person_Entered",
                "camera_id": "CAM_CORRIDOR",
                "zone_id": "Main_Corridor",
                "bbox": "(10, 10, 40, 80)",
                "crop_path": crop,
                "confidence": 0.9,
                "mode": "archive",
                "embedding": None,
            },
            {
                "reconciled_time": "2026-12-05T20:05:20",
                "raw_dvr_time": "2026-12-05T20:02:00",
                "offset_sec": -200.0,
                "entity_id": "Person_01",
                "event_type": "Person_Entered",
                "camera_id": "CAM_HALLWAY",
                "zone_id": "Hallway_B",
                "bbox": "(20, 10, 50, 80)",
                "crop_path": crop,
                "confidence": 0.9,
                "mode": "archive",
                "embedding": None,
            },
            {
                "reconciled_time": "2026-12-05T20:05:25",
                "raw_dvr_time": "2026-12-05T20:05:25",
                "offset_sec": 0.0,
                "entity_id": "DOOR_LAB_204",
                "event_type": "Door_Opened",
                "camera_id": "CAM_LAB_DOOR",
                "zone_id": "Lab_Entrance",
                "bbox": "(300, 80, 400, 240)",
                "crop_path": crop,
                "confidence": 0.95,
                "mode": "archive",
                "embedding": None,
            },
            {
                "reconciled_time": "2026-12-05T20:05:30",
                "raw_dvr_time": "2026-12-05T20:05:30",
                "offset_sec": 0.0,
                "entity_id": "Person_02",
                "event_type": "Person_Entered",
                "camera_id": "CAM_LAB_DOOR",
                "zone_id": "Lab_Entrance",
                "bbox": "(50, 20, 90, 120)",
                "crop_path": crop,
                "confidence": 0.9,
                "mode": "archive",
                "embedding": None,
            },
        ])

        qa_correct = 0
        valid_rates = []
        for q, expect_evidence in FORENSIC_QUESTIONS:
            ans = answer_forensic_query(q, db)
            valid_rates.append(ans.get("citation_validity_rate", 1.0))
            has_ev = len(ans.get("citations", [])) > 0 and ans["answer"] != "No evidence found."
            if has_ev == expect_evidence:
                qa_correct += 1

    summary = {
        "seeds": seeds,
        "clock_offset_mae_sec": round(float(np.mean(maes)), 3),
        "per_seed_mae_sec": [round(m, 3) for m in maes],
        "kendall_tau_mean": round(float(np.mean(taus)), 3),
        "citation_validity_rate": round(float(np.mean(valid_rates)), 4),
        "qa_accuracy_20q": round(qa_correct / len(FORENSIC_QUESTIONS), 4),
        "qa_correct": qa_correct,
        "qa_total": len(FORENSIC_QUESTIONS),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_5_seed_benchmark()
