"""
Generate a 15-second (960x540 @ 20 FPS) browser-playable H.264 movie-style intro trailer
using real CCTV human footage (data/real_sources/people-detection.mp4).
"""

import os
import subprocess
import cv2
import numpy as np


def _load_clip_frames(path: str, max_frames: int = 120, size=(300, 220)):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(fr, size))
    cap.release()
    return frames


def _tint(frame: np.ndarray, mode: str) -> np.ndarray:
    f = frame.astype(np.float32)
    if mode == "green":
        f[:, :, 0] *= 0.72
        f[:, :, 1] *= 1.22
        f[:, :, 2] *= 0.70
    elif mode == "warm":
        f[:, :, 0] *= 0.58
        f[:, :, 1] *= 1.02
        f[:, :, 2] *= 1.28
    elif mode == "cool":
        f[:, :, 0] *= 1.20
        f[:, :, 1] *= 0.96
        f[:, :, 2] *= 0.80
    return np.clip(f, 0, 255).astype(np.uint8)


def generate_intro_trailer(out_path: str = "data/chronosight_intro.mp4") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw_tmp = out_path.replace(".mp4", "_raw.mp4")

    src1 = "data/real_sources/people-detection.mp4"
    src2 = "data/real_sources/store-aisle-detection.mp4"
    f1 = _load_clip_frames(src1, max_frames=160) if os.path.exists(src1) else []
    f2 = _load_clip_frames(src2, max_frames=160) if os.path.exists(src2) else f1
    if not f1:
        f1 = [np.full((220, 300, 3), 40, dtype=np.uint8) for _ in range(160)]
        f2 = f1

    W, H, FPS = 960, 540, 20
    TOTAL = 15 * FPS  # 300 frames = 15.0 seconds
    writer = cv2.VideoWriter(raw_tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    for i in range(TOTAL):
        t = i / FPS
        canvas = np.full((H, W, 3), (14, 19, 34), dtype=np.uint8)

        # Subtle grid lines
        for gx in range(0, W, 80):
            cv2.line(canvas, (gx, 0), (gx, H), (22, 30, 50), 1)
        for gy in range(0, H, 80):
            cv2.line(canvas, (0, gy), (W, gy), (22, 30, 50), 1)

        if t < 4.0:
            # ACT 1: THE CRISIS — 3 disjoint cameras with wrong clocks + color casts
            cv2.putText(canvas, "INCIDENT ALERT: 8 DISJOINT CAMPUS DVRs", (45, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (248, 250, 252), 2)
            cv2.putText(canvas, "Unsynchronized clocks | 2s motion gaps | Severe color mismatch", (45, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (248, 113, 113), 2)

            p1 = _tint(f1[i % len(f1)], "cool")
            p2 = _tint(f1[(i + 25) % len(f1)], "green")
            p3 = _tint(f2[(i + 15) % len(f2)], "warm")

            # Simulate 2-second black packet drop on CAM_HALLWAY between 2.0s and 3.2s
            if 2.0 <= t <= 3.2:
                p2 = np.zeros_like(p2)
                cv2.putText(p2, "MOTION GAP / SIGNAL LOST", (22, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            panels = [
                (25, p1, "CAM_GATE | 20:05:10", (56, 189, 248)),
                (330, p2, "CAM_HALL | 20:00:35 (-4m35s)", (248, 113, 113)),
                (635, p3, "CAM_LAB  | 20:09:15 (+4m05s)", (251, 191, 36)),
            ]
            for px, img, lbl, col in panels:
                canvas[120:340, px:px + 300] = img
                cv2.rectangle(canvas, (px, 120), (px + 300, 340), col, 2)
                cv2.rectangle(canvas, (px, 344), (px + 300, 376), (30, 41, 59), -1)
                cv2.putText(canvas, lbl, (px + 8, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)

            cv2.putText(canvas, "Which camera is telling the truth?", (260, 445),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (251, 191, 36), 2)

        elif t < 7.5:
            # ACT 2: WHY MANUAL & GENERIC AI FAIL
            cv2.putText(canvas, "THE BOTTLENECK", (45, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (248, 113, 113), 3)
            items = [
                ("1. Manual Scrubbing:", "Security wastes HOURS checking 8+ unsynced DVRs", 150),
                ("2. Wrong Order:", "Events appear out of sequence due to +-5 min drift", 225),
                ("3. Color Mismatch:", "Green fluorescent vs warm tungsten breaks Re-ID", 300),
                ("4. Generic LLMs:", "Uploading raw clips to AI risks hallucinated timestamps", 375),
            ]
            for k, v, y in items:
                cv2.putText(canvas, k, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (251, 191, 36), 2)
                cv2.putText(canvas, v, (340, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 232, 240), 2)

        elif t < 12.0:
            # ACT 3: CHRONOSIGHT 3-TIER SOLUTION
            cv2.putText(canvas, "ENTER CHRONOSIGHT: 3-TIER VIDEO AI", (45, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (56, 189, 248), 3)

            raw_p = _tint(f1[i % len(f1)], "green")
            clean_p = f1[i % len(f1)]
            canvas[110:330, 60:360] = raw_p
            canvas[110:330, 580:880] = clean_p
            cv2.rectangle(canvas, (60, 110), (360, 330), (248, 113, 113), 2)
            cv2.rectangle(canvas, (580, 110), (880, 330), (16, 185, 129), 2)
            # Simulated clean detection box on normalized frame
            cv2.rectangle(canvas, (670, 155), (725, 290), (16, 185, 129), 2)
            cv2.putText(canvas, "Person_01 (0.94)", (665, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 185, 129), 2)

            cv2.putText(canvas, "RAW DRIFTED FEED", (115, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 113, 113), 2)
            cv2.putText(canvas, "-->", (445, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (56, 189, 248), 3)
            cv2.putText(canvas, "COLOR-FIXED + SYNCED", (615, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (16, 185, 129), 2)

            cv2.putText(canvas, "Gray-World + CLAHE  |  YOLOv8n + ResNet18 Re-ID  |  MAD Clock Solver", (85, 445),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.66, (226, 232, 240), 2)

        else:
            # ACT 4: FINALE PAYOFF
            cv2.putText(canvas, "CHRONOSIGHT", (290, 185),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
            cv2.putText(canvas, "1 UNIFIED TIMELINE  •  0% HALLUCINATION  •  PHOTO PROOF", (115, 265),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, (16, 185, 129), 2)
            cv2.putText(canvas, "Upload Clips  -->  Sync Clocks  -->  Ask by Text or Voice", (145, 345),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.78, (56, 189, 248), 2)

        # Progress bar at bottom
        prog_w = int((i / TOTAL) * W)
        cv2.rectangle(canvas, (0, H - 6), (prog_w, H), (6, 182, 212), -1)
        writer.write(canvas)

    writer.release()

    # Re-encode to browser-compatible H.264 yuv420p via FFmpeg
    cmd = [
        "ffmpeg", "-y", "-i", raw_tmp,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
        "-movflags", "+faststart", out_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    if os.path.exists(raw_tmp):
        os.remove(raw_tmp)
    return out_path


if __name__ == "__main__":
    p = generate_intro_trailer()
    print(f"Generated {p} ({os.path.getsize(p)/1024:.1f} KB)")
