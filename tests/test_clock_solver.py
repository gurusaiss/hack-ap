"""Unit tests for P0.3 Clock Solver (MAD outlier rejection, linear drift, topology, adversarial)."""

from datetime import datetime, timedelta

import numpy as np

from src.clock_solver import (
    robust_estimate_offset_and_drift,
    solve_dvr_clock_offsets,
    solve_dvr_clock_offsets_detailed,
)


def _unit_emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=560).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


def test_robust_offset_and_linear_drift_recovery():
    # True offset = +120s, true linear drift = +1000 ppm (0.001 s/s)
    samples = [
        (0.0, 120.0, 0.95),
        (100.0, 120.1, 0.95),
        (200.0, 120.2, 0.95),
        (300.0, 120.3, 0.95),
        (150.0, 999.0, 0.90),  # adversarial outlier
    ]
    est = robust_estimate_offset_and_drift(samples)
    assert abs(est["offset_sec"] - 120.0) <= 0.5
    assert abs(est["drift_ppm"] - 1000.0) <= 50.0
    assert est["anchors_used"] == 4
    assert est["uncertainty_sec"] >= 0.0


def test_clock_solver_known_ground_truth_and_few_anchors():
    base = datetime(2026, 12, 5, 20, 0, 0)
    emb1 = _unit_emb(1)
    emb2 = _unit_emb(2)

    # True offsets relative to CAM_LAB_DOOR (0s):
    # CAM_CORRIDOR = -240s, CAM_HALLWAY = +180s
    tracklets = [
        {
            "uid": "cor_1",
            "camera_id": "CAM_CORRIDOR",
            "raw_start_dt": base + timedelta(seconds=0 - 240),
            "raw_end_dt": base + timedelta(seconds=5 - 240),
            "embedding": emb1,
            "events": [],
        },
        {
            "uid": "hal_1",
            "camera_id": "CAM_HALLWAY",
            "raw_start_dt": base + timedelta(seconds=6 + 180),
            "raw_end_dt": base + timedelta(seconds=14 + 180),
            "embedding": emb1,
            "events": [],
        },
        {
            "uid": "lab_1",
            "camera_id": "CAM_LAB_DOOR",
            "raw_start_dt": base + timedelta(seconds=15),
            "raw_end_dt": base + timedelta(seconds=21),
            "embedding": emb1,
            "events": [],
        },
        {
            "uid": "iso_1",
            "camera_id": "CAM_ISOLATED",
            "raw_start_dt": base + timedelta(seconds=30),
            "raw_end_dt": base + timedelta(seconds=35),
            "embedding": emb2,
            "events": [],
        },
    ]

    res = solve_dvr_clock_offsets_detailed(tracklets, reference_cam="CAM_LAB_DOOR")
    offs = res["offsets_sec"]
    assert abs(offs["CAM_LAB_DOOR"] - 0.0) < 0.1
    assert abs(offs["CAM_CORRIDOR"] - (-240.0)) <= 2.0
    assert abs(offs["CAM_HALLWAY"] - 180.0) <= 2.0
    assert offs["CAM_ISOLATED"] == 0.0  # isolated camera fallback
    assert res["details"]["CAM_ISOLATED"]["anchors_used"] == 0

    # Backward-compatible tuple wrapper
    o2, gmap = solve_dvr_clock_offsets(tracklets, reference_cam="CAM_LAB_DOOR")
    assert o2 == offs
    assert gmap["cor_1"] == gmap["hal_1"] == gmap["lab_1"]
