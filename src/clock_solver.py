"""
Core Innovation: Cross-Camera DVR Clock-Offset Solver & Entity Re-ID Linker.
Automatically reconciles independent, desynchronized DVR clocks without manual scrubbing:
1. Matches local tracklets across clips within the same camera (stitching 2-second gaps).
2. Matches shared entities across different cameras using color-normalized Re-ID embeddings.
3. Computes pairwise clock-offset constraints (t_cam_b - t_cam_a - expected_transit_sec)
   and solves for each DVR's clock drift using outlier-resistant median/graph propagation.
4. Outputs unified Reconciled_Time for every event and global Entity_IDs across cameras.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np

from src.tracker_reid import cosine_similarity


# Typical physical walking transit time (seconds) between adjacent campus zones
TRANSIT_PRIORS_SEC = {
    ("CAM_CORRIDOR", "CAM_HALLWAY"): 1.0,
    ("CAM_HALLWAY", "CAM_LAB_DOOR"): 1.0,
    ("CAM_CORRIDOR", "CAM_LAB_DOOR"): 10.0,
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
    for cam, items in by_cam.items():
        items.sort(key=lambda x: x["raw_start_dt"])
        merged: List[Dict] = []
        for cur in items:
            matched = False
            for prev in reversed(merged):
                gap = (cur["raw_start_dt"] - prev["raw_end_dt"]).total_seconds()
                if 0 <= gap <= max_gap_sec:
                    sim = cosine_similarity(cur["embedding"], prev["embedding"])
                    if sim >= sim_threshold:
                        # Merge cur into prev
                        prev["raw_end_dt"] = max(prev["raw_end_dt"], cur["raw_end_dt"])
                        prev["events"].extend(cur["events"])
                        prev["embedding"] = (prev["embedding"] + cur["embedding"]) / 2.0
                        matched = True
                        break
            if not matched:
                merged.append(cur)
        merged_all.extend(merged)
    return merged_all


def solve_dvr_clock_offsets(
    tracklets: List[Dict],
    reference_cam: str = "CAM_LAB_DOOR",
    reid_threshold: float = 0.84,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Estimate clock offset (in seconds) for each camera relative to reference_cam:
        raw_dvr_time = true_time + offset_sec
        reconciled_time = raw_dvr_time - offset_sec

    Returns:
        offsets_sec: {camera_id: offset_seconds}
        global_entity_map: {tracklet_uid: global_entity_id}
    """
    cams = sorted({t["camera_id"] for t in tracklets})
    if not cams:
        return {}, {}
    if reference_cam not in cams:
        reference_cam = cams[0]

    # Group tracklets by camera
    by_cam: Dict[str, List[Dict]] = {c: [] for c in cams}
    for t in tracklets:
        by_cam[t["camera_id"]].append(t)

    # Find high-confidence cross-camera entity matches -> pairwise offset votes
    pair_votes: Dict[Tuple[str, str], List[float]] = {}
    entity_edges: List[Tuple[str, str, float]] = []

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
                    # Expected physical transit time if known
                    transit_ab = TRANSIT_PRIORS_SEC.get((cam_a, cam_b))
                    transit_ba = TRANSIT_PRIORS_SEC.get((cam_b, cam_a))

                    if transit_ab is not None:
                        # B happened after A by ~transit_ab true seconds:
                        # (t_b_start - offset_b) - (t_a_end - offset_a) ≈ transit_ab
                        # => offset_b - offset_a ≈ (t_b_start - t_a_end) - transit_ab
                        diff = (best_tb["raw_start_dt"] - ta["raw_end_dt"]).total_seconds() - transit_ab
                    elif transit_ba is not None:
                        diff = (best_tb["raw_end_dt"] - ta["raw_start_dt"]).total_seconds() + transit_ba
                    else:
                        # Midpoint alignment if no directional prior
                        mid_a = ta["raw_start_dt"] + (ta["raw_end_dt"] - ta["raw_start_dt"]) / 2
                        mid_b = best_tb["raw_start_dt"] + (best_tb["raw_end_dt"] - best_tb["raw_start_dt"]) / 2
                        diff = (mid_b - mid_a).total_seconds()

                    pair_votes.setdefault((cam_a, cam_b), []).append(diff)
                    pair_votes.setdefault((cam_b, cam_a), []).append(-diff)
                    entity_edges.append((ta["uid"], best_tb["uid"], best_sim))

    # Propagate median pairwise offsets from reference_cam via BFS
    offsets_sec: Dict[str, float] = {reference_cam: 0.0}
    queue = [reference_cam]
    while queue:
        cur = queue.pop(0)
        for nxt in cams:
            if nxt in offsets_sec:
                continue
            if (cur, nxt) in pair_votes and pair_votes[(cur, nxt)]:
                med_diff = float(np.median(pair_votes[(cur, nxt)]))
                offsets_sec[nxt] = round(offsets_sec[cur] + med_diff, 1)
                queue.append(nxt)

    # Fallback for any isolated camera
    for c in cams:
        offsets_sec.setdefault(c, 0.0)

    # Build global Entity_IDs via connected components over matched tracklets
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

    for u, v, _ in entity_edges:
        union(u, v)

    # Assign clean human-readable Entity IDs (Person_01, Person_02, ...)
    root_to_label: Dict[str, str] = {}
    global_entity_map: Dict[str, str] = {}
    counter = 1
    # Sort tracklets chronologically after offset correction for deterministic labeling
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

    return offsets_sec, global_entity_map
