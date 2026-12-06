"""Unit tests for P0.2 FFmpeg Degradation Harness."""

import os
import subprocess

import cv2
import numpy as np

from src.degrade import split_and_degrade_archive


def _make_dummy_video(path: str, fps: int = 10, secs: int = 12):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (640, 480))
    for i in range(fps * secs):
        fr = np.full((480, 640, 3), 180, dtype=np.uint8)
        cv2.rectangle(fr, (40 + i * 3, 120), (90 + i * 3, 280), (50, 80, 200), -1)
        writer.write(fr)
    writer.release()


def test_split_and_degrade_archive_seedable_and_conflicting_metadata(tmp_path):
    src_a = str(tmp_path / "src_a.mp4")
    src_b = str(tmp_path / "src_b.mp4")
    _make_dummy_video(src_a, fps=10, secs=12)
    _make_dummy_video(src_b, fps=10, secs=12)

    out_dir = str(tmp_path / "degraded")
    manifest = split_and_degrade_archive(
        source_clips={"CAM_CORRIDOR": src_a, "CAM_HALLWAY": src_b},
        output_dir=out_dir,
        seed=123,
        chunk_sec=5.0,
        gap_sec=2.0,
        conflict_metadata_sec=90.0,
    )
    assert manifest["seed"] == 123
    assert len(manifest["clips"]) == 4

    clip0 = manifest["clips"][0]
    assert clip0["filename_time"] != clip0["metadata_creation_time"]

    cap = cv2.VideoCapture(clip0["path"])
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 352
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 288
    cap.release()

    # Verify container creation_time metadata was written by FFmpeg
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format_tags=creation_time",
            "-of", "default=noprint_wrappers=1:nokey=1",
            clip0["path"],
        ],
        text=True,
    ).strip()
    assert probe != ""
