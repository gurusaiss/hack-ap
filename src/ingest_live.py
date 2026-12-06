"""
P1.6: Continuous Live Ingestion & Online Sliding-Window Clock Re-Solver.
- Consumes RTSP/HTTP streams or a watched folder of rolling clips.
- Tolerates erratic FPS and dropped frames.
- Updates offsets online via sliding-window re-solve.
- Provides a simulated 'live' replay mode for the demo.
"""

import glob
import os
import time
from datetime import datetime
from typing import Callable, Dict, Generator, List, Optional

import cv2

from src.clock_solver import solve_dvr_clock_offsets_detailed
from src.database import ChronoDatabase, EventType
from src.preprocess import parse_dvr_all_timestamps, preprocess_frame
from src.tracker_reid import EntityDetector, extract_appearance_embedding, save_evidence_crop


class LiveStreamIngestor:
    """Incremental live stream / rolling-folder ingestor with online offset updates."""

    def __init__(self, db: ChronoDatabase, crops_dir: str, window_size: int = 30):
        self.db = db
        self.crops_dir = crops_dir
        self.window_size = window_size
        self.detector = EntityDetector(weights="yolov8n.pt")
        self.seen_files: set = set()
        self.sliding_tracklets: List[Dict] = []

    def process_frame(self, raw_frame, cam_id: str, frame_dt: Optional[datetime] = None) -> List[Dict]:
        """Process a single live frame, tolerating erratic FPS and saving crops."""
        if frame_dt is None:
            frame_dt = datetime.now()
        norm = preprocess_frame(raw_frame)
        detections = self.detector.detect_and_track_people(norm, cam_id)
        events: List[Dict] = []

        for d_i, (x1, y1, x2, y2, conf, bt_id) in enumerate(detections):
            label = f"Live_ID_{bt_id}" if bt_id is not None else f"Live_Person_{d_i+1}"
            emb = extract_appearance_embedding(norm, (x1, y1, x2, y2))
            crop_path = save_evidence_crop(
                raw_frame, (x1, y1, x2, y2), self.crops_dir,
                f"live_{cam_id}_{frame_dt.strftime('%H%M%S')}_{d_i}",
            )
            ev = {
                "reconciled_time": frame_dt.isoformat(timespec="seconds"),
                "raw_dvr_time": frame_dt.isoformat(timespec="seconds"),
                "offset_sec": 0.0,
                "entity_id": label,
                "event_type": EventType.LIVE_DETECTION.value,
                "camera_id": cam_id,
                "zone_id": cam_id,
                "bbox": str((x1, y1, x2, y2)),
                "crop_path": crop_path,
                "confidence": round(float(conf), 2),
                "mode": "live",
                "embedding": emb,
            }
            events.append(ev)
            self.sliding_tracklets.append({
                "uid": f"live_{cam_id}_{len(self.sliding_tracklets)}",
                "camera_id": cam_id,
                "raw_start_dt": frame_dt,
                "raw_end_dt": frame_dt,
                "embedding": emb,
                "events": [ev],
            })

        self.sliding_tracklets = self.sliding_tracklets[-self.window_size:]
        if events:
            self.db.insert_events(events)
        return events

    def update_offsets_online(self) -> Dict[str, float]:
        """Re-solve clock offsets over the current sliding window."""
        if len(self.sliding_tracklets) < 2:
            return {}
        res = solve_dvr_clock_offsets_detailed(self.sliding_tracklets)
        offsets = res["offsets_sec"]
        if offsets:
            self.db.upsert_clock_offsets(offsets, datetime.now().isoformat(timespec="seconds"))
        return offsets

    def poll_watched_folder(self, folder_path: str) -> int:
        """Ingest any newly arrived .mp4/.avi rolling clips in `folder_path`."""
        clips = sorted(
            glob.glob(os.path.join(folder_path, "*.mp4"))
            + glob.glob(os.path.join(folder_path, "*.avi"))
        )
        new_events = 0
        for cp in clips:
            if cp in self.seen_files:
                continue
            self.seen_files.add(cp)
            meta = parse_dvr_all_timestamps(cp)
            cam_id = meta["camera_id"]
            cap = cv2.VideoCapture(cp)
            if not cap.isOpened():
                continue
            idx = 0
            while True:
                ret, fr = cap.read()
                if not ret:
                    break
                if idx % 5 == 0:
                    evs = self.process_frame(fr, cam_id)
                    new_events += len(evs)
                idx += 1
            cap.release()
        if new_events:
            self.update_offsets_online()
        return new_events


def simulate_live_replay(
    archive_dir: str,
    db: ChronoDatabase,
    crops_dir: str,
    delay_sec: float = 0.05,
    max_frames_per_clip: int = 12,
    on_frame: Optional[Callable[[Dict], None]] = None,
) -> Generator[Dict, None, None]:
    """
    Simulate live RTSP replay by streaming DVR clips frame-by-frame into `LiveStreamIngestor`.
    """
    ingestor = LiveStreamIngestor(db=db, crops_dir=crops_dir)
    clips = sorted(glob.glob(os.path.join(archive_dir, "*.mp4")))
    for cp in clips:
        meta = parse_dvr_all_timestamps(cp)
        cam_id = meta["camera_id"]
        cap = cv2.VideoCapture(cp)
        if not cap.isOpened():
            continue
        f_idx = 0
        while f_idx < max_frames_per_clip:
            ret, fr = cap.read()
            if not ret:
                break
            evs = ingestor.process_frame(fr, cam_id)
            payload = {"camera_id": cam_id, "frame_idx": f_idx, "events": evs}
            if on_frame:
                on_frame(payload)
            yield payload
            f_idx += 1
            if delay_sec > 0:
                time.sleep(delay_sec)
        cap.release()
    ingestor.update_offsets_online()
