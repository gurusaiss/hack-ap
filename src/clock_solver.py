"""
Core Innovation: Cross-Camera DVR Clock-Offset & Drift Solver + Entity Re-ID Linker.
Automatically reconciles independent, desynchronized DVR clocks without manual scrubbing:
1. Loads camera topology graph (config/topology.yaml) with min/max transit times.
2. Matches local tracklets across clips within the same camera (stitching 2-second gaps).
3. Matches shared entities and physical anchor events across cameras using color-normalized Re-ID embeddings.
4. Uses MAD outlier rejection + weighted linear regression to estimate constant offset_sec,
   linear drift_ppm, uncertainty_sec, and anchors_used per camera.
5. Outputs unified Reconciled_Time for every event and global Entity_IDs across cameras.
"""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from src.tracker_reid import cosine_similarity


DEFAULT_TOPOLOGY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "topology.yaml",
)

TRANSIT_PRIORS_SEC = {
    ("CAM_CORRIDOR", "CAM_HALLWAY"): 1.0,
    ("CAM_HALLWAY", "CAM_LAB_DOOR"): 1.0,
    ("CAM_CORRIDOR", "CAM_LAB_DOOR"): 10.0,
}


def load_camera_topology(topology_path: Optional[str] = None) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Load camera transit min/max/expected bounds from YAML config."""
    path = topology_path or DEFAULT_TOPOLOGY_PATH
    edges: Dict[Tuple[str, str], Dict[str, float]] = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        for edge in cfg.get("edges", []):
            edges[(edge["from"], edge["to"])] = {
                "min_sec": float(edge.get("min_sec", 0.0)),
                "max_sec": float(edge.get("max_sec", 60.0)),
                "expected_sec": float(edge.get("expected_sec", 1.0)),
            }
    if not edges:
        for (a, b), exp in TRANSIT_PRIORS_SEC.items():
            edges[(a, b)] = {"min_sec": 0.0, "max_sec": max(20.0, exp * 3.0), "expected_sec": exp}
    return edges


def robust_estimate_offset_and_drift(
    samples: List[Tuple[float, float, float]]
) -> Dict[str, float]:
    """
    Given samples of (t_rel_sec, diff_sec, weight), perform MAD outlier rejection
    and fit linear drift: diff(t) = offset_sec + slope * t_rel_sec.
    Returns {offset_sec, drift_ppm, uncertainty_sec, anchors_used}.
    """
    if not samples:
        return {"offset_sec": 0.0, "drift_ppm": 0.0, "uncertainty_sec": 0.0, "anchors_used": 0}

    diffs = np.array([s[1] for s in samples], dtype=np.float64)
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))

    if len(samples) >= 3:
        thresh = max(3.0, 2.5 * 1.4826 * mad)
        inliers = [s for s in samples if abs(s[1] - med) <= thresh]
        if not inliers:
            inliers = samples
    else:
        inliers = samples

    t_vals = np.array([s[0] for s in inliers], dtype=np.float64)
    y_vals = np.array([s[1] for s in inliers], dtype=np.float64)
    w_vals = np.array([max(0.01, s[2]) for s in inliers], dtype=np.float64)

    offset_sec = float(np.median(y_vals))
    drift_ppm = 0.0
    if len(inliers) >= 2 and float(np.ptp(t_vals)) >= 5.0:
        w_sqrt = np.sqrt(w_vals)
        t_mean = float(np.average(t_vals, weights=w_vals))
        y_mean = float(np.average(y_vals, weights=w_vals))
        denom = float(np.sum(w_vals * (t_vals - t_mean) ** 2))
        if denom > 1e-6:
            slope = float(np.sum(w_vals * (t_vals - t_mean) * (y_vals - y_mean)) / denom)
            drift_ppm = round(slope * 1e6, 2)
            offset_sec = float(y_mean - slope * t_mean)

    inlier_mad = float(np.median(np.abs(y_vals - np.median(y_vals))))
    sigma = max(0.5, 1.4826 * inlier_mad)
    uncertainty_sec = round(1.96 * sigma / np.sqrt(max(1, len(inliers))), 2)

    return {
        "offset_sec": round(offset_sec, 2),
        "drift_ppm": drift_ppm,
        "uncertainty_sec": uncertainty_sec,
        "anchors_used": int(len(inliers)),
    }


def cluster_within_camera_tracklets(
    tracklets: List[Dict], sim_threshold: float = 0.80, max_gap_sec: float = 6.0
) -> List[Dict]:
    """
    Merge fragmented tracklets within the same camera caused by 2-second DVR clip gaps.
    """
    by_cam: Dict[str, List[Dict]] = {}
    for t in tracklets:
        by_cam.setdefault(t["camera_id"], []).append(t)

    merged_all = []
    for _, items in by_cam.items():
        items.sort(key=lambda x: x["raw_start_dt"])
        merged: List[Dict] = []
        for cur in items:
            matched = False
            for prev in reversed(merged):
                gap = (cur["raw_start_dt"] - prev["raw_end_dt"]).total_seconds()
                if 0 <= gap <= max_gap_sec:
                    sim = cosine_similarity(cur["embedding"], prev["embedding"])
                    if sim >= sim_threshold:
                        prev["raw_end_dt"] = max(prev["raw_end_dt"], cur["raw_end_dt"])
                        prev["events"].extend(cur["events"])
                        prev["embedding"] = (prev["embedding"] + cur["embedding"]) / 2.0
                        matched = True
                        break
            if not matched:
                merged.append(cur)
        merged_all.extend(merged)
    return merged_all


def solve_dvr_clock_offsets_detailed(
    tracklets: List[Dict],
    reference_cam: str = "CAM_LAB_DOOR",
    reid_threshold: float = 0.84,
    topology_path: Optional[str] = None,
    anchor_events: Optional[List[Dict]] = None,
) -> Dict:
    """
    Estimate clock offset, linear drift (ppm), uncertainty interval, and anchors used
    for each camera relative to `reference_cam`.
    """
    cams = sorted({t["camera_id"] for t in tracklets})
    if not cams:
        return {"offsets_sec": {}, "details": {}, "global_entity_map": {}, "rejected_edges": 0}
    if reference_cam not in cams:
        reference_cam = cams[0]

    topology = load_camera_topology(topology_path)
    by_cam: Dict[str, List[Dict]] = {c: [] for c in cams}
    for t in tracklets:
        by_cam[t["camera_id"]].append(t)

    t0_ref = min(t["raw_start_dt"] for t in tracklets)
    pair_samples: Dict[Tuple[str, str], List[Tuple[float, float, float]]] = {}
    entity_edges: List[Tuple[str, str, float]] = []

    # 1. Cross-camera person transit anchors
    for i, cam_a in enumerate(cams):
        for cam_b in cams[i + 1:]:
            for ta in by_cam[cam_a]:
                best_tb = None
                best_sim = 0.0
                for tb in by_cam[cam_b]:
                    sim = cosine_similarity(ta["embedding"], tb["embedding"])
                    if sim > best_sim:
                        best_sim = sim
                        best_tb = tb
                if best_tb is not None and best_sim >= reid_threshold:
                    edge_ab = topology.get((cam_a, cam_b))
                    edge_ba = topology.get((cam_b, cam_a))

                    if edge_ab is not None:
                        diff = (best_tb["raw_start_dt"] - ta["raw_end_dt"]).total_seconds() - edge_ab["expected_sec"]
                    elif edge_ba is not None:
                        diff = (best_tb["raw_end_dt"] - ta["raw_start_dt"]).total_seconds() + edge_ba["expected_sec"]
                    else:
                        mid_a = ta["raw_start_dt"] + (ta["raw_end_dt"] - ta["raw_start_dt"]) / 2
                        mid_b = best_tb["raw_start_dt"] + (best_tb["raw_end_dt"] - best_tb["raw_start_dt"]) / 2
                        diff = (mid_b - mid_a).total_seconds()

                    t_rel = (ta["raw_start_dt"] - t0_ref).total_seconds()
                    pair_samples.setdefault((cam_a, cam_b), []).append((t_rel, diff, best_sim))
                    pair_samples.setdefault((cam_b, cam_a), []).append((t_rel, -diff, best_sim))
                    entity_edges.append((ta["uid"], best_tb["uid"], best_sim))

    # 2. Optional physical anchor events (e.g. same DOOR_OPEN seen by multiple cameras)
    if anchor_events:
        by_anchor_type: Dict[str, List[Dict]] = {}
        for ae in anchor_events:
            by_anchor_type.setdefault(ae.get("anchor_id", "DOOR"), []).append(ae)
        for _, grp in by_anchor_type.items():
            for i, a1 in enumerate(grp):
                for a2 in grp[i + 1:]:
                    c1, c2 = a1["camera_id"], a2["camera_id"]
                    if c1 == c2:
                        continue
                    diff = (a2["raw_dt"] - a1["raw_dt"]).total_seconds()
                    t_rel = (a1["raw_dt"] - t0_ref).total_seconds()
                    pair_samples.setdefault((c1, c2), []).append((t_rel, diff, 1.0))
                    pair_samples.setdefault((c2, c1), []).append((t_rel, -diff, 1.0))

    # Propagate robust estimates from reference_cam via BFS
    offsets_sec: Dict[str, float] = {reference_cam: 0.0}
    details: Dict[str, Dict] = {
        reference_cam: {"offset_sec": 0.0, "drift_ppm": 0.0, "uncertainty_sec": 0.0, "anchors_used": 0}
    }
    queue = [reference_cam]
    while queue:
        cur = queue.pop(0)
        for nxt in cams:
            if nxt in offsets_sec:
                continue
            samples = pair_samples.get((cur, nxt))
            if samples:
                est = robust_estimate_offset_and_drift(samples)
                offsets_sec[nxt] = round(offsets_sec[cur] + est["offset_sec"], 1)
                details[nxt] = {
                    "offset_sec": offsets_sec[nxt],
                    "drift_ppm": est["drift_ppm"],
                    "uncertainty_sec": est["uncertainty_sec"],
                    "anchors_used": est["anchors_used"],
                }
                queue.append(nxt)

    for c in cams:
        offsets_sec.setdefault(c, 0.0)
        details.setdefault(c, {"offset_sec": 0.0, "drift_ppm": 0.0, "uncertainty_sec": 999.0, "anchors_used": 0})

    # Post-solve topology plausibility check: reject Re-ID edges that violate min/max transit
    uid_to_tracklet = {t["uid"]: t for t in tracklets}
    valid_edges: List[Tuple[str, str, float]] = []
    rejected_edges = 0
    for u, v, sim in entity_edges:
        tu, tv = uid_to_tracklet[u], uid_to_tracklet[v]
        cu, cv = tu["camera_id"], tv["camera_id"]
        ru_end = tu["raw_end_dt"] - timedelta(seconds=offsets_sec.get(cu, 0.0))
        rv_start = tv["raw_start_dt"] - timedelta(seconds=offsets_sec.get(cv, 0.0))
        edge_uv = topology.get((cu, cv))
        if edge_uv is not None:
            transit = (rv_start - ru_end).total_seconds()
            if transit < edge_uv["min_sec"] - 5.0 or transit > edge_uv["max_sec"] + 5.0:
                rejected_edges += 1
                continue
        valid_edges.append((u, v, sim))

    # Build global Entity_IDs via connected components
    parent: Dict[str, str] = {t["uid"]: t["uid"] for t in tracklets}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u: str, v: str) -> None:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    for u, v, _ in valid_edges:
        union(u, v)

    root_to_label: Dict[str, str] = {}
    global_entity_map: Dict[str, str] = {}
    counter = 1
    sorted_t = sorted(
        tracklets,
        key=lambda x: x["raw_start_dt"] - timedelta(seconds=offsets_sec.get(x["camera_id"], 0.0)),
    )
    for t in sorted_t:
        r = find(t["uid"])
        if r not in root_to_label:
            root_to_label[r] = f"Person_{counter:02d}"
            counter += 1
        global_entity_map[t["uid"]] = root_to_label[r]

    return {
        "offsets_sec": offsets_sec,
        "details": details,
        "global_entity_map": global_entity_map,
        "rejected_edges": rejected_edges,
    }


def solve_dvr_clock_offsets(
    tracklets: List[Dict],
    reference_cam: str = "CAM_LAB_DOOR",
    reid_threshold: float = 0.84,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Backward-compatible wrapper returning (offsets_sec, global_entity_map)."""
    res = solve_dvr_clock_offsets_detailed(
        tracklets=tracklets,
        reference_cam=reference_cam,
        reid_threshold=reid_threshold,
    )
    return res["offsets_sec"], res["global_entity_map"]
