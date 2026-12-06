"""
Tier 1: Video Decoding & Preprocessing (OpenCV + FFmpeg + Albumentations).
- Decodes low-res (240p-480p), low-FPS (3-8 FPS) DVR video containers (.mp4/.avi) and live frames.
- Extracts raw DVR filename timestamps & camera IDs.
- Neutralizes severe color balance mismatches (fluorescent green vs tungsten warm) via Gray-World normalization.
- Applies Albumentations preprocessing pipeline (CLAHE + GaussianBlur/MedianBlur) for degraded CCTV feeds.
"""

import os
import re
import subprocess
from datetime import datetime
from typing import Generator, Optional, Tuple

import albumentations as A
import cv2
import numpy as np


# Albumentations preprocessing pipeline for degraded CCTV feeds
_ALBUMENTATIONS_PIPE = A.Compose([
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
    A.GaussianBlur(blur_limit=(3, 3), p=1.0),
])


def parse_dvr_filename_metadata(filename: str) -> Tuple[str, Optional[datetime]]:
    """
    Extract Camera ID and raw DVR timestamp from:
    1) Filename pattern: CAM_HALLWAY_20261205_200905_part4.mp4
    2) MP4/AVI container metadata (`creation_time`) via ffprobe
    """
    base = os.path.basename(filename)
    m = re.match(r"^([A-Za-z0-9_]+?)_(\d{8})_(\d{6})", base)
    if m:
        cam_id = m.group(1)
        dt = datetime.strptime(f"{m.group(2)}_{m.group(3)}", "%Y%m%d_%H%M%S")
        return cam_id, dt

    cam_match = re.match(r"^(CAM_[A-Za-z0-9_]+)", base, re.IGNORECASE)
    cam_id = cam_match.group(1).upper() if cam_match else os.path.splitext(base)[0].upper()

    # Try ffprobe container creation_time metadata
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format_tags=creation_time",
                "-of", "default=noprint_wrappers=1:nokey=1",
                filename,
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            dt = datetime.fromisoformat(out.replace("Z", "+00:00")).replace(tzinfo=None)
            return cam_id, dt
    except Exception:
        pass

    return cam_id, None


def parse_dvr_all_timestamps(filename: str) -> dict:
    """
    Extract both filename timestamp and container `creation_time` metadata,
    detecting any deliberate or accidental conflict between the two.
    """
    base = os.path.basename(filename)
    cam_id = "UNKNOWN_CAM"
    filename_dt: Optional[datetime] = None
    metadata_dt: Optional[datetime] = None

    m = re.match(r"^([A-Za-z0-9_]+?)_(\d{8})_(\d{6})", base)
    if m:
        cam_id = m.group(1)
        filename_dt = datetime.strptime(f"{m.group(2)}_{m.group(3)}", "%Y%m%d_%H%M%S")
    else:
        cam_match = re.match(r"^(CAM_[A-Za-z0-9_]+)", base, re.IGNORECASE)
        cam_id = cam_match.group(1).upper() if cam_match else os.path.splitext(base)[0].upper()

    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format_tags=creation_time",
                "-of", "default=noprint_wrappers=1:nokey=1",
                filename,
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            metadata_dt = datetime.fromisoformat(out.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        pass

    conflict_sec = 0.0
    if filename_dt is not None and metadata_dt is not None:
        conflict_sec = abs((metadata_dt - filename_dt).total_seconds())

    selected_dt = filename_dt or metadata_dt
    return {
        "camera_id": cam_id,
        "filename_dt": filename_dt,
        "metadata_dt": metadata_dt,
        "conflict_sec": conflict_sec,
        "selected_dt": selected_dt,
    }


def ffmpeg_degrade_clip(input_path: str, output_path: str, fps: int = 5, bitrate: str = "256k") -> bool:
    """
    Optional FFmpeg helper to transcode/simulate legacy 240p-480p low-FPS H.264 DVR streams.
    """
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vf", f"scale=480:360,fps={fps}",
        "-b:v", bitrate, "-c:v", "libx264", "-preset", "ultrafast",
        output_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return res.returncode == 0
    except Exception:
        return False


def normalize_color_balance_gray_world(frame: np.ndarray) -> np.ndarray:
    """
    Gray-World white balance algorithm to neutralize severe fluorescent-green
    or tungsten-warm color casts across independent DVRs.
    """
    f = frame.astype(np.float32)
    roi = f[30:, :, :] if f.shape[0] > 40 else f
    avg_b = np.mean(roi[:, :, 0]) + 1e-5
    avg_g = np.mean(roi[:, :, 1]) + 1e-5
    avg_r = np.mean(roi[:, :, 2]) + 1e-5
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    f[:, :, 0] *= (avg_gray / avg_b)
    f[:, :, 1] *= (avg_gray / avg_g)
    f[:, :, 2] *= (avg_gray / avg_r)
    return np.clip(f, 0, 255).astype(np.uint8)


def preprocess_frame(frame: np.ndarray, target_size: Tuple[int, int] = (480, 360)) -> np.ndarray:
    """
    Normalize resolution, neutralize DVR color cast, and run Albumentations enhancement.
    """
    if frame.shape[1] != target_size[0] or frame.shape[0] != target_size[1]:
        frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)

    # 1. Neutralize DVR color cast (fluorescent green / tungsten warm)
    balanced = normalize_color_balance_gray_world(frame)

    # 2. Run Albumentations (CLAHE + noise smoothing)
    rgb = cv2.cvtColor(balanced, cv2.COLOR_BGR2RGB)
    augmented = _ALBUMENTATIONS_PIPE(image=rgb)["image"]
    return cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)


def stream_video_frames(
    video_path: str,
    target_fps: float = 4.0,
) -> Generator[Tuple[int, float, np.ndarray, np.ndarray], None, None]:
    """
    Yield (frame_idx, rel_sec, raw_frame, normalized_frame) from a video file,
    resampling to target_fps for consistent processing across erratic 3-8 FPS feeds.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0 or native_fps > 120:
        native_fps = 5.0

    step = max(1, int(round(native_fps / target_fps)))
    idx = 0
    while True:
        ret, raw = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rel_sec = idx / native_fps
            norm = preprocess_frame(raw)
            yield idx, rel_sec, raw, norm
        idx += 1

    cap.release()
