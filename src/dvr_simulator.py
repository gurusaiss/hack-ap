"""
Tier 1 (Simulation & Testbench): Synthetic Disjoint DVR Archive Generator.
Generates realistic multi-camera campus CCTV footage per HackAP Problem 7 specs:
- 3 independent cameras: CAM_LAB_DOOR, CAM_HALLWAY, CAM_CORRIDOR
- Low resolution (480x360), low FPS (4-5 FPS)
- Desynchronized DVR clocks (random +-5 min shifts in filenames, metadata, & burned-in OSD)
- Fragmented motion-triggered clips with 2-second gaps
- Severe color balance mismatches (fluorescent green cast vs tungsten warm cast)
"""

import json
import os
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _apply_color_cast(frame: np.ndarray, cast_type: str) -> np.ndarray:
    """Apply realistic CCTV color balance mismatches."""
    f = frame.astype(np.float32)
    if cast_type == "fluorescent_green":
        # Boost green, suppress red/blue
        f[:, :, 0] *= 0.78  # B
        f[:, :, 1] *= 1.18  # G
        f[:, :, 2] *= 0.75  # R
    elif cast_type == "tungsten_warm":
        # Boost red/yellow, suppress blue
        f[:, :, 0] *= 0.62  # B
        f[:, :, 1] *= 1.02  # G
        f[:, :, 2] *= 1.25  # R
    elif cast_type == "aged_cool":
        f[:, :, 0] *= 1.15  # B
        f[:, :, 1] *= 0.98  # G
        f[:, :, 2] *= 0.85  # R
    # Add subtle sensor grain/noise
    noise = np.random.normal(0, 4.0, f.shape).astype(np.float32)
    f = np.clip(f + noise, 0, 255).astype(np.uint8)
    return f


def _draw_scene_background(
    w: int, h: int, cam_id: str, door_open: bool
) -> np.ndarray:
    """Draw a clean architectural background for each camera view."""
    frame = np.full((h, w, 3), 215, dtype=np.uint8)
    # Floor
    cv2.rectangle(frame, (0, int(h * 0.68)), (w, h), (165, 165, 170), -1)
    # Wall baseboard
    cv2.line(frame, (0, int(h * 0.68)), (w, int(h * 0.68)), (90, 90, 95), 2)

    if cam_id == "CAM_LAB_DOOR":
        # Lab Door on right side
        door_rect = (int(w * 0.68), int(h * 0.22), int(w * 0.22), int(h * 0.46))
        x, y, dw, dh = door_rect
        if door_open:
            cv2.rectangle(frame, (x, y), (x + dw, y + dh), (35, 40, 45), -1)
            cv2.putText(
                frame, "OPEN", (x + 12, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 220, 70), 2
            )
        else:
            cv2.rectangle(frame, (x, y), (x + dw, y + dh), (120, 95, 75), -1)
            cv2.rectangle(frame, (x, y), (x + dw, y + dh), (70, 55, 45), 2)
            cv2.circle(frame, (x + 12, y + dh // 2), 4, (200, 200, 150), -1)
        cv2.putText(
            frame, "AI LAB 204", (x - 5, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1
        )
    elif cam_id == "CAM_HALLWAY":
        # Hallway lockers / pillars
        cv2.rectangle(frame, (30, int(h * 0.25)), (90, int(h * 0.68)), (150, 155, 165), -1)
        cv2.rectangle(frame, (w - 90, int(h * 0.25)), (w - 30, int(h * 0.68)), (150, 155, 165), -1)
        cv2.putText(
            frame, "HALLWAY B", (w // 2 - 45, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1
        )
    else:
        # CAM_CORRIDOR
        cv2.rectangle(frame, (int(w * 0.42), int(h * 0.24)), (int(w * 0.58), int(h * 0.68)), (130, 130, 140), -1)
        cv2.putText(
            frame, "MAIN CORRIDOR", (w // 2 - 65, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1
        )
    return frame


def _draw_person(
    frame: np.ndarray,
    cx: int,
    cy: int,
    jacket_bgr: Tuple[int, int, int],
    pants_bgr: Tuple[int, int, int],
    has_bag: bool = False,
) -> Tuple[int, int, int, int]:
    """Draw a distinct articulated person silhouette & return bounding box."""
    # Torso (jacket)
    cv2.rectangle(frame, (cx - 14, cy - 38), (cx + 14, cy - 4), jacket_bgr, -1)
    # Legs (pants)
    cv2.rectangle(frame, (cx - 12, cy - 4), (cx - 2, cy + 32), pants_bgr, -1)
    cv2.rectangle(frame, (cx + 2, cy - 4), (cx + 12, cy + 32), pants_bgr, -1)
    # Head
    cv2.circle(frame, (cx, cy - 50), 10, (195, 165, 145), -1)
    if has_bag:
        cv2.rectangle(frame, (cx + 12, cy - 32), (cx + 22, cy - 10), (45, 45, 55), -1)
    return (max(0, cx - 20), max(0, cy - 62), min(frame.shape[1], cx + 24), min(frame.shape[0], cy + 35))


def generate_synthetic_dvr_dataset(output_dir: str, seed: int = 42) -> Dict:
    """
    Generate a multi-camera disjoint DVR archive with:
    - True incident window: 20:05:00 to 20:09:00 (8:05 PM - 8:09 PM)
    - Random +-5 min clock offsets per camera DVR
    - Color balance mismatches (fluorescent_green, tungsten_warm, aged_cool)
    - Fragmented motion clips with 2-second gaps
    """
    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    w, h = 480, 360
    fps = 4  # Low FPS (3-8 FPS constraint)

    # True base start time: 2026-12-05 20:05:00 (8:05 PM)
    base_true_time = datetime(2026, 12, 5, 20, 5, 0)

    # True DVR clock offsets in seconds (within +-5 minutes = +-300s)
    # Reference camera is CAM_LAB_DOOR (0s), or all 3 have independent offsets
    true_offsets = {
        "CAM_LAB_DOOR": 0,       # Reference or +0s
        "CAM_HALLWAY": 245,      # +4 min 05 sec fast
        "CAM_CORRIDOR": -280,    # -4 min 40 sec slow
    }

    color_casts = {
        "CAM_LAB_DOOR": "fluorescent_green",
        "CAM_HALLWAY": "tungsten_warm",
        "CAM_CORRIDOR": "aged_cool",
    }

    # Define 3 distinct people with distinct clothing profiles
    actors = {
        "Subject_Alpha": {"jacket": (30, 40, 185), "pants": (45, 45, 50), "bag": True},     # Red jacket
        "Subject_Beta": {"jacket": (180, 95, 35), "pants": (180, 175, 165), "bag": False}, # Blue jacket
        "Subject_Gamma": {"jacket": (40, 145, 65), "pants": (55, 55, 65), "bag": True},    # Green jacket
    }

    # Ground-truth timeline of events (seconds since base_true_time)
    # Total duration: 60 seconds simulated compressed incident window (representing 20:05 - 20:06+)
    # Subject_Alpha walks Corridor -> Hallway -> Lab Door -> Opens Lab Door at t=24s
    # Subject_Beta walks Hallway -> Lab Door at t=36s (within 5 min of door opening!)
    # Subject_Gamma walks Corridor at t=48s
    clip_specs = [
        # CAM_CORRIDOR clips
        {"cam": "CAM_CORRIDOR", "t_start": 0, "t_end": 12, "actor": "Subject_Alpha", "x0": 40, "x1": 430, "door_open_t": None},
        # 2-second gap (12..14)
        {"cam": "CAM_CORRIDOR", "t_start": 14, "t_end": 26, "actor": "Subject_Beta", "x0": 40, "x1": 430, "door_open_t": None},
        # 2-second gap (26..28)
        {"cam": "CAM_CORRIDOR", "t_start": 44, "t_end": 56, "actor": "Subject_Gamma", "x0": 420, "x1": 50, "door_open_t": None},

        # CAM_HALLWAY clips (Subject_Alpha arrives t=10..20; Subject_Beta arrives t=24..36)
        {"cam": "CAM_HALLWAY", "t_start": 9, "t_end": 21, "actor": "Subject_Alpha", "x0": 40, "x1": 440, "door_open_t": None},
        # 2-second gap (21..23)
        {"cam": "CAM_HALLWAY", "t_start": 23, "t_end": 37, "actor": "Subject_Beta", "x0": 40, "x1": 440, "door_open_t": None},

        # CAM_LAB_DOOR clips (Subject_Alpha arrives t=19, opens door at t=24; Subject_Beta passes at t=35..44)
        {"cam": "CAM_LAB_DOOR", "t_start": 18, "t_end": 30, "actor": "Subject_Alpha", "x0": 40, "x1": 350, "door_open_t": 24},
        # 2-second gap (30..32)
        {"cam": "CAM_LAB_DOOR", "t_start": 32, "t_end": 44, "actor": "Subject_Beta", "x0": 40, "x1": 340, "door_open_t": 24},
    ]

    manifest_clips = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for idx, spec in enumerate(clip_specs):
        cam = spec["cam"]
        offset = true_offsets[cam]
        cast = color_casts[cam]
        actor_name = spec["actor"]
        actor_cfg = actors[actor_name]

        t0 = spec["t_start"]
        t1 = spec["t_end"]
        dvr_start_dt = base_true_time + timedelta(seconds=t0 + offset)
        fname = f"{cam}_{dvr_start_dt.strftime('%Y%m%d_%H%M%S')}_part{idx+1}.mp4"
        fpath = os.path.join(output_dir, fname)

        writer = cv2.VideoWriter(fpath, fourcc, fps, (w, h))
        total_frames = (t1 - t0) * fps

        for f_idx in range(total_frames):
            cur_true_sec = t0 + (f_idx / fps)
            cur_dvr_dt = base_true_time + timedelta(seconds=cur_true_sec + offset)

            is_door_open = spec["door_open_t"] is not None and cur_true_sec >= spec["door_open_t"]
            frame = _draw_scene_background(w, h, cam, door_open=is_door_open)

            # Linear actor movement across the view
            progress = f_idx / max(1, total_frames - 1)
            cx = int(spec["x0"] + (spec["x1"] - spec["x0"]) * progress)
            cy = int(h * 0.64)
            _draw_person(
                frame, cx, cy,
                jacket_bgr=actor_cfg["jacket"],
                pants_bgr=actor_cfg["pants"],
                has_bag=actor_cfg["bag"],
            )

            # Apply legacy color cast + noise
            frame = _apply_color_cast(frame, cast)

            # Burn-in desynchronized DVR OSD timestamp
            osd_text = f"{cam} | {cur_dvr_dt.strftime('%Y-%m-%d %H:%M:%S')}"
            cv2.rectangle(frame, (5, 5), (305, 27), (0, 0, 0), -1)
            cv2.putText(
                frame, osd_text, (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1
            )

            writer.write(frame)

        writer.release()
        manifest_clips.append({
            "filename": fname,
            "path": fpath,
            "camera_id": cam,
            "dvr_start_time": dvr_start_dt.isoformat(),
            "true_start_time": (base_true_time + timedelta(seconds=t0)).isoformat(),
            "true_offset_sec": offset,
            "color_cast": cast,
            "fps": fps,
        })

    manifest = {
        "base_true_time": base_true_time.isoformat(),
        "true_offsets_sec": true_offsets,
        "clips": manifest_clips,
    }
    with open(os.path.join(output_dir, "ground_truth_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def generate_real_cctv_dvr_dataset(
    output_dir: str,
    source_video: str = "data/real_sources/people-detection.mp4",
) -> Dict:
    """
    Generate a disjoint, clock-drifted, color-mismatched 8-camera DVR archive (16 clips)
    from REAL human CCTV footage:
    - Downscales to 480x360 @ 4 FPS
    - Splits into disjoint motion clips with 2-second gaps
    - Applies +-5 min clock drift + burned-in DVR OSD timestamps
    - Applies fluorescent_green vs tungsten_warm vs aged_cool color casts
    """
    import urllib.request

    os.makedirs(output_dir, exist_ok=True)
    for old_f in os.listdir(output_dir):
        if old_f.endswith(".mp4") or old_f.endswith(".avi") or old_f.endswith(".json"):
            os.remove(os.path.join(output_dir, old_f))

    sources_dir = os.path.dirname(source_video) or "data/real_sources"
    os.makedirs(sources_dir, exist_ok=True)
    aisle_video = os.path.join(sources_dir, "store-aisle-detection.mp4")

    if not os.path.exists(source_video):
        url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"
        urllib.request.urlretrieve(url, source_video)
    if not os.path.exists(aisle_video):
        try:
            url2 = "https://github.com/intel-iot-devkit/sample-videos/raw/master/store-aisle-detection.mp4"
            urllib.request.urlretrieve(url2, aisle_video)
        except Exception:
            aisle_video = source_video

    def _load_frames(vpath: str, max_secs: float = 40.0, sample_fps: float = 4.0):
        cap = cv2.VideoCapture(vpath)
        sfps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        step = max(1, int(round(sfps / sample_fps)))
        frames = []
        idx = 0
        max_idx = int(sfps * max_secs)
        while idx < max_idx:
            ret, fr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(cv2.resize(fr, (480, 360)))
            idx += 1
        cap.release()
        return frames, sfps / step

    p_frames, p_fps = _load_frames(source_video, max_secs=45.0)
    a_frames, a_fps = _load_frames(aisle_video, max_secs=45.0)
    if not p_frames:
        raise RuntimeError(f"Could not decode frames from {source_video}")
    if not a_frames:
        a_frames, a_fps = p_frames, p_fps

    base_true_time = datetime.now().replace(microsecond=0) - timedelta(minutes=15)
    fps = 4
    true_offsets = {
        "CAM_MAIN_GATE": -290.0,
        "CAM_CORRIDOR": 0.0,
        "CAM_HALLWAY": -275.0,
        "CAM_LAB_DOOR": 245.0,
        "CAM_STAIRWELL_N": -140.0,
        "CAM_ELEVATOR": 185.0,
        "CAM_SERVER_ROOM": -85.0,
        "CAM_EXIT_SOUTH": 280.0,
    }
    color_casts = {
        "CAM_MAIN_GATE": "tungsten_warm",
        "CAM_CORRIDOR": "aged_cool",
        "CAM_HALLWAY": "fluorescent_green",
        "CAM_LAB_DOOR": "tungsten_warm",
        "CAM_STAIRWELL_N": "fluorescent_green",
        "CAM_ELEVATOR": "aged_cool",
        "CAM_SERVER_ROOM": "fluorescent_green",
        "CAM_EXIT_SOUTH": "tungsten_warm",
    }

    # 8 cameras x 2 disjoint clips each (16 real-world CCTV clips with 2s gaps)
    clip_specs = [
        {"cam": "CAM_MAIN_GATE", "t_start": 0, "t_end": 7, "src": "people"},
        {"cam": "CAM_MAIN_GATE", "t_start": 9, "t_end": 16, "src": "people"},
        {"cam": "CAM_CORRIDOR", "t_start": 3, "t_end": 10, "src": "people"},
        {"cam": "CAM_CORRIDOR", "t_start": 12, "t_end": 19, "src": "people"},
        {"cam": "CAM_HALLWAY", "t_start": 6, "t_end": 13, "src": "people"},
        {"cam": "CAM_HALLWAY", "t_start": 15, "t_end": 22, "src": "people"},
        {"cam": "CAM_LAB_DOOR", "t_start": 9, "t_end": 16, "src": "people"},
        {"cam": "CAM_LAB_DOOR", "t_start": 18, "t_end": 25, "src": "people"},
        {"cam": "CAM_STAIRWELL_N", "t_start": 12, "t_end": 19, "src": "people"},
        {"cam": "CAM_STAIRWELL_N", "t_start": 21, "t_end": 28, "src": "aisle"},
        {"cam": "CAM_ELEVATOR", "t_start": 15, "t_end": 22, "src": "aisle"},
        {"cam": "CAM_ELEVATOR", "t_start": 24, "t_end": 31, "src": "aisle"},
        {"cam": "CAM_SERVER_ROOM", "t_start": 18, "t_end": 25, "src": "aisle"},
        {"cam": "CAM_SERVER_ROOM", "t_start": 27, "t_end": 34, "src": "aisle"},
        {"cam": "CAM_EXIT_SOUTH", "t_start": 21, "t_end": 28, "src": "aisle"},
        {"cam": "CAM_EXIT_SOUTH", "t_start": 30, "t_end": 37, "src": "aisle"},
    ]

    manifest_clips = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for idx, spec in enumerate(clip_specs):
        cam = spec["cam"]
        offset = true_offsets[cam]
        cast = color_casts[cam]
        t0, t1 = spec["t_start"], spec["t_end"]
        dvr_start_dt = base_true_time + timedelta(seconds=t0 + offset)
        fname = f"{cam}_{dvr_start_dt.strftime('%Y%m%d_%H%M%S')}_real_part{idx+1}.mp4"
        fpath = os.path.join(output_dir, fname)

        frames_pool, pool_fps = (p_frames, p_fps) if spec["src"] == "people" else (a_frames, a_fps)

        writer = cv2.VideoWriter(fpath, fourcc, fps, (480, 360))
        total_frames = (t1 - t0) * fps

        for f_idx in range(total_frames):
            cur_true_sec = t0 + (f_idx / fps)
            cur_dvr_dt = base_true_time + timedelta(seconds=cur_true_sec + offset)
            src_idx = min(len(frames_pool) - 1, int(cur_true_sec * pool_fps))
            frame = _apply_color_cast(frames_pool[src_idx], cast)

            osd_text = f"{cam} | {cur_dvr_dt.strftime('%Y-%m-%d %H:%M:%S')}"
            cv2.rectangle(frame, (5, 5), (320, 27), (0, 0, 0), -1)
            cv2.putText(
                frame, osd_text, (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1,
            )
            writer.write(frame)

        writer.release()
        manifest_clips.append({
            "filename": fname,
            "path": fpath,
            "camera_id": cam,
            "dvr_start_time": dvr_start_dt.isoformat(),
            "true_start_time": (base_true_time + timedelta(seconds=t0)).isoformat(),
            "true_offset_sec": offset,
            "color_cast": cast,
            "fps": fps,
        })

    manifest = {
        "base_true_time": base_true_time.isoformat(),
        "true_offsets_sec": true_offsets,
        "source": "Real CCTV Human Footage (8 DVRs, 16 clips)",
        "clips": manifest_clips,
    }
    with open(os.path.join(output_dir, "ground_truth_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    del p_frames, a_frames
    import gc
    gc.collect()
    return manifest
