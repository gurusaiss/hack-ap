"""
End-to-End 3-Tier Video AI Pipeline Orchestrator.
Supports BOTH required modes (HackAP PDF p. 1):
1. Historical Batch Processing: Ingests fragmented, desynchronized DVR archives (.mp4/.avi),
   normalizes color casts (OpenCV/Albumentations), runs YOLOv8 + ByteTrack + ResNet18 Re-ID,
   solves DVR clock offsets, and indexes unified Reconciled_Time events into SQLite + ChromaDB.
2. Continuous Live Feed Ingestion: Processes live camera/webcam/stream frames in real time.
"""

import glob
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.clock_solver import cluster_within_camera_tracklets, solve_dvr_clock_offsets
from src.database import ChronoDatabase
from src.preprocess import parse_dvr_filename_metadata, preprocess_frame, stream_video_frames
from src.tracker_reid import (
    EntityDetector,
    cosine_similarity,
    detect_door_open_event,
    extract_appearance_embedding,
    save_evidence_crop,
)


ZONE_MAP = {
    "CAM_MAIN_GATE": "Main_Gate",
    "CAM_CORRIDOR": "Main_Corridor",
    "CAM_HALLWAY": "Hallway_B",
    "CAM_LAB_DOOR": "Lab_Entrance",
    "CAM_STAIRWELL_N": "North_Stairwell",
    "CAM_ELEVATOR": "Elevator_Lobby",
    "CAM_SERVER_ROOM": "Server_Room_Wing",
    "CAM_EXIT_SOUTH": "South_Exit",
}


def process_dvr_archive(
    archive_dir: str,
    db: ChronoDatabase,
    crops_dir: str,
    target_fps: float = 4.0,
) -> Dict:
    """
    Run the full 3-tier pipeline on a folder of disjoint, unsynchronized DVR clips.
    """
    video_files = sorted(
        glob.glob(os.path.join(archive_dir, "*.mp4"))
        + glob.glob(os.path.join(archive_dir, "*.avi"))
    )
    if not video_files:
        raise FileNotFoundError(f"No .mp4 or .avi DVR clips found in {archive_dir}")

    detector = EntityDetector(weights="yolov8n.pt")
    db.clear_all()

    raw_tracklets: List[Dict] = []
    door_raw_events: List[Dict] = []

    for clip_idx, vpath in enumerate(video_files):
        cam_id, dvr_start_dt = parse_dvr_filename_metadata(vpath)
        if dvr_start_dt is None:
            dvr_start_dt = datetime.now()
        zone_id = ZONE_MAP.get(cam_id, cam_id)

        active_tracks: List[Dict] = []
        door_already_open = False

        for frame_idx, rel_sec, raw_frame, norm_frame in stream_video_frames(vpath, target_fps=target_fps):
            cur_dvr_dt = dvr_start_dt + timedelta(seconds=rel_sec)

            if not door_already_open and detect_door_open_event(norm_frame, cam_id):
                door_already_open = True
                h, w = raw_frame.shape[:2]
                door_bbox = (int(w * 0.68), int(h * 0.22), int(w * 0.90), int(h * 0.68))
                crop_path = save_evidence_crop(
                    raw_frame, door_bbox, crops_dir,
                    f"door_{cam_id}_{clip_idx}_{frame_idx}"
                )
                door_raw_events.append({
                    "raw_dvr_dt": cur_dvr_dt,
                    "entity_id": "DOOR_LAB_204",
                    "event_type": "Door_Opened",
                    "camera_id": cam_id,
                    "zone_id": zone_id,
                    "bbox": str(door_bbox),
                    "crop_path": crop_path,
                    "confidence": 0.96,
                })

            detections = detector.detect_and_track_people(norm_frame, cam_id)
            for det_i, (x1, y1, x2, y2, conf, bt_id) in enumerate(detections):
                bbox = (x1, y1, x2, y2)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                emb = extract_appearance_embedding(norm_frame, bbox)

                best_tr = None
                best_score = 0.0
                for tr in active_tracks:
                    if (cur_dvr_dt - tr["raw_end_dt"]).total_seconds() > 2.5:
                        continue
                    if bt_id is not None and tr.get("bt_id") == bt_id:
                        best_tr = tr
                        break
                    dist = np.hypot(cx - tr["last_cx"], cy - tr["last_cy"])
                    sim = cosine_similarity(emb, tr["embedding"])
                    if dist < 110 and sim > 0.65:
                        score = sim - (dist / 500.0)
                        if score > best_score:
                            best_score = score
                            best_tr = tr

                if best_tr is None:
                    uid = f"{cam_id}_clip{clip_idx}_tr{len(active_tracks)+1}"
                    crop_path = save_evidence_crop(
                        raw_frame, bbox, crops_dir, f"{uid}_enter_{frame_idx}"
                    )
                    new_tr = {
                        "uid": uid,
                        "bt_id": bt_id,
                        "camera_id": cam_id,
                        "zone_id": zone_id,
                        "raw_start_dt": cur_dvr_dt,
                        "raw_end_dt": cur_dvr_dt,
                        "last_cx": cx,
                        "last_cy": cy,
                        "embedding": emb,
                        "events": [{
                            "raw_dvr_dt": cur_dvr_dt,
                            "event_type": "Person_Entered",
                            "camera_id": cam_id,
                            "zone_id": zone_id,
                            "bbox": str(bbox),
                            "crop_path": crop_path,
                            "confidence": conf,
                            "embedding": emb,
                        }],
                    }
                    active_tracks.append(new_tr)
                else:
                    best_tr["raw_end_dt"] = cur_dvr_dt
                    best_tr["last_cx"] = cx
                    best_tr["last_cy"] = cy
                    best_tr["embedding"] = 0.7 * best_tr["embedding"] + 0.3 * emb
                    last_ev_dt = best_tr["events"][-1]["raw_dvr_dt"]
                    if (cur_dvr_dt - last_ev_dt).total_seconds() >= 4.0:
                        crop_path = save_evidence_crop(
                            raw_frame, bbox, crops_dir, f"{best_tr['uid']}_step_{frame_idx}"
                        )
                        best_tr["events"].append({
                            "raw_dvr_dt": cur_dvr_dt,
                            "event_type": "Person_Transit",
                            "camera_id": cam_id,
                            "zone_id": zone_id,
                            "bbox": str(bbox),
                            "crop_path": crop_path,
                            "confidence": conf,
                            "embedding": emb,
                        })

        raw_tracklets.extend(active_tracks)

    stitched_tracklets = cluster_within_camera_tracklets(raw_tracklets)
    offsets_sec, entity_map = solve_dvr_clock_offsets(stitched_tracklets)
    db.upsert_clock_offsets(offsets_sec, datetime.now().isoformat())

    db_events: List[Dict] = []
    for tr in stitched_tracklets:
        global_eid = entity_map[tr["uid"]]
        off = offsets_sec.get(tr["camera_id"], 0.0)
        for ev in tr["events"]:
            rec_dt = ev["raw_dvr_dt"] - timedelta(seconds=off)
            db_events.append({
                "reconciled_time": rec_dt.isoformat(timespec="seconds"),
                "raw_dvr_time": ev["raw_dvr_dt"].isoformat(timespec="seconds"),
                "offset_sec": off,
                "entity_id": global_eid,
                "event_type": ev["event_type"],
                "camera_id": ev["camera_id"],
                "zone_id": ev["zone_id"],
                "bbox": ev["bbox"],
                "crop_path": ev["crop_path"],
                "confidence": round(float(ev["confidence"]), 2),
                "mode": "archive",
                "embedding": ev.get("embedding"),
            })

    for dev in door_raw_events:
        off = offsets_sec.get(dev["camera_id"], 0.0)
        rec_dt = dev["raw_dvr_dt"] - timedelta(seconds=off)
        db_events.append({
            "reconciled_time": rec_dt.isoformat(timespec="seconds"),
            "raw_dvr_time": dev["raw_dvr_dt"].isoformat(timespec="seconds"),
            "offset_sec": off,
            "entity_id": dev["entity_id"],
            "event_type": dev["event_type"],
            "camera_id": dev["camera_id"],
            "zone_id": dev["zone_id"],
            "bbox": dev["bbox"],
            "crop_path": dev["crop_path"],
            "confidence": dev["confidence"],
            "mode": "archive",
            "embedding": None,
        })

    db_events.sort(key=lambda x: x["reconciled_time"])
    db.insert_events(db_events)

    return {
        "clips_processed": len(video_files),
        "tracklets_stitched": len(stitched_tracklets),
        "events_indexed": len(db_events),
        "vectors_indexed": db.get_vector_count(),
        "estimated_offsets_sec": offsets_sec,
    }


def process_live_frame_batch(
    video_source: str,
    cam_id: str,
    db: ChronoDatabase,
    crops_dir: str,
    max_frames: int = 30,
) -> Tuple[List[Dict], List[np.ndarray]]:
    """
    Continuous Live Feed Ingestion mode (for webcam index '0' or live stream file).
    """
    detector = EntityDetector(weights="yolov8n.pt")
    src = int(video_source) if video_source.isdigit() else video_source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return [], []

    zone_id = ZONE_MAP.get(cam_id, cam_id)
    live_events: List[Dict] = []
    previews: List[np.ndarray] = []

    for f_i in range(max_frames):
        ret, raw = cap.read()
        if not ret:
            break
        norm = preprocess_frame(raw)
        detections = detector.detect_and_track_people(norm, cam_id)
        vis = norm.copy()
        now_dt = datetime.now()

        for d_i, (x1, y1, x2, y2, conf, bt_id) in enumerate(detections):
            label = f"Live_ID_{bt_id}" if bt_id is not None else f"Live_Person_{d_i+1}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis, label, (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
            )
            if f_i % 8 == 0:
                emb = extract_appearance_embedding(norm, (x1, y1, x2, y2))
                crop_path = save_evidence_crop(
                    raw, (x1, y1, x2, y2), crops_dir, f"live_{cam_id}_{f_i}_{d_i}"
                )
                live_events.append({
                    "reconciled_time": now_dt.isoformat(timespec="seconds"),
                    "raw_dvr_time": now_dt.isoformat(timespec="seconds"),
                    "offset_sec": 0.0,
                    "entity_id": label,
                    "event_type": "Live_Detection",
                    "camera_id": cam_id,
                    "zone_id": zone_id,
                    "bbox": str((x1, y1, x2, y2)),
                    "crop_path": crop_path,
                    "confidence": round(float(conf), 2),
                    "mode": "live",
                    "embedding": emb,
                })
        previews.append(vis)

    cap.release()
    if live_events:
        db.insert_events(live_events)
    return live_events, previews
