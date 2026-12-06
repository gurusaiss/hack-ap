"""
Tier 1 (Degradation Harness): Seedable, parameterized FFmpeg CCTV degradation.
Implements HackAP Problem 7 Simulation Setup:
- FFmpeg downscale to 352x288, variable 3-8 FPS, -b:v 256k
- Packet-drop simulation: drop 1s of frames every 10s
- Per-camera color casts (fluorescent green vs. tungsten warm via channel gains)
- Independent filename timestamp shift AND MP4 container `creation_time` metadata shift
  (including deliberate filename vs. metadata conflicts)
- Disjoint chunk splitting with 2-second gaps
"""

import json
import os
import random
import shutil
import subprocess
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


_CHANNEL_GAINS = {
    "fluorescent_green": (0.75, 1.18, 0.78),  # R, G, B
    "tungsten_warm": (1.25, 1.02, 0.62),
    "aged_cool": (0.85, 0.98, 1.15),
    "neutral": (1.0, 1.0, 1.0),
}


def degrade_clip_ffmpeg(
    input_path: str,
    output_path: str,
    width: int = 352,
    height: int = 288,
    fps: int = 5,
    bitrate: str = "256k",
    color_cast: str = "neutral",
    drop_1s_every_10s: bool = True,
    creation_time: Optional[datetime] = None,
    start_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> bool:
    """
    Degrade a video clip using FFmpeg per HackAP Problem 7 specs.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    r_g, g_g, b_g = _CHANNEL_GAINS.get(color_cast, (1.0, 1.0, 1.0))

    vf_parts = [
        f"scale={width}:{height}",
        f"fps={fps}",
        f"colorchannelmixer=rr={r_g}:gg={g_g}:bb={b_g}",
    ]
    if drop_1s_every_10s:
        # Drop frames where mod(t, 10) >= 9 (1s dropped every 10s)
        vf_parts.append("select='lt(mod(t,10),9)',setpts=N/({fps}*TB)".format(fps=fps))

    cmd = ["ffmpeg", "-y"]
    if start_sec is not None:
        cmd.extend(["-ss", f"{start_sec:.2f}"])
    cmd.extend(["-i", input_path])
    if duration_sec is not None:
        cmd.extend(["-t", f"{duration_sec:.2f}"])

    cmd.extend([
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264",
        "-b:v", bitrate,
        "-preset", "ultrafast",
        "-an",
    ])

    if creation_time is not None:
        cmd.extend(["-metadata", f"creation_time={creation_time.strftime('%Y-%m-%dT%H:%M:%SZ')}"])

    cmd.append(output_path)
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    return res.returncode == 0 and os.path.exists(output_path)


def split_and_degrade_archive(
    source_clips: Dict[str, str],
    output_dir: str,
    seed: int = 42,
    base_true_time: Optional[datetime] = None,
    chunk_sec: float = 10.0,
    gap_sec: float = 2.0,
    fps_range: Tuple[int, int] = (3, 8),
    bitrate: str = "256k",
    max_drift_sec: int = 300,
    conflict_metadata_sec: float = 0.0,
) -> Dict:
    """
    Create a seedable, degraded multi-camera DVR archive with:
    - 352x288 resolution, erratic 3-8 FPS, -b:v 256k, 1s/10s packet drops
    - Random +-5 min clock shifts applied to filenames & container creation_time
    - Optional deliberate conflict between filename time and container metadata time
    - Disjoint chunks with 2-second gaps
    """
    rng = random.Random(seed)
    if base_true_time is None:
        base_true_time = datetime(2026, 12, 5, 20, 5, 0)

    os.makedirs(output_dir, exist_ok=True)
    for f in os.listdir(output_dir):
        if f.endswith((".mp4", ".avi", ".json")):
            os.remove(os.path.join(output_dir, f))

    casts = ["fluorescent_green", "tungsten_warm", "aged_cool"]
    true_offsets: Dict[str, float] = {}
    manifest_clips: List[Dict] = []

    cam_names = sorted(source_clips.keys())
    for idx, cam_id in enumerate(cam_names):
        if idx == 0:
            offset = 0.0
        else:
            offset = float(rng.randint(-max_drift_sec, max_drift_sec))
        true_offsets[cam_id] = offset
        cast = casts[idx % len(casts)]
        cam_fps = rng.randint(fps_range[0], fps_range[1])

        src = source_clips[cam_id]
        part = 1
        t_cur = 0.0
        # Produce 2 disjoint chunks with gap_sec between them
        for _ in range(2):
            true_start = base_true_time + timedelta(seconds=t_cur)
            filename_dt = true_start + timedelta(seconds=offset)
            metadata_dt = filename_dt + timedelta(seconds=conflict_metadata_sec)

            out_name = f"{cam_id}_{filename_dt.strftime('%Y%m%d_%H%M%S')}_part{part}.mp4"
            out_path = os.path.join(output_dir, out_name)

            ok = degrade_clip_ffmpeg(
                input_path=src,
                output_path=out_path,
                width=352,
                height=288,
                fps=cam_fps,
                bitrate=bitrate,
                color_cast=cast,
                drop_1s_every_10s=True,
                creation_time=metadata_dt,
                start_sec=t_cur,
                duration_sec=chunk_sec,
            )
            if not ok:
                shutil.copy2(src, out_path)

            manifest_clips.append({
                "filename": out_name,
                "path": out_path,
                "camera_id": cam_id,
                "filename_time": filename_dt.isoformat(),
                "metadata_creation_time": metadata_dt.isoformat(),
                "true_start_time": true_start.isoformat(),
                "true_offset_sec": offset,
                "color_cast": cast,
                "fps": cam_fps,
            })
            t_cur += chunk_sec + gap_sec
            part += 1

    manifest = {
        "seed": seed,
        "base_true_time": base_true_time.isoformat(),
        "true_offsets_sec": true_offsets,
        "conflict_metadata_sec": conflict_metadata_sec,
        "clips": manifest_clips,
    }
    with open(os.path.join(output_dir, "ground_truth_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
