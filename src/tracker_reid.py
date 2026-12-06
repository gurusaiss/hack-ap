"""
Tier 2: Detection, Tracking & Re-ID (YOLOv8 + ByteTrack + Lightweight ResNet18 Backbone).
- Uses Ultralytics YOLOv8n + ByteTrack (`tracker="bytetrack.yaml"`) for person detection & tracking.
- Uses OpenCV motion-gated fallback when processing stylized synthetic silhouettes if YOLO detects 0 boxes.
- Uses a lightweight ResNet18 (`torchvision.models.resnet18`) + color-normalized HSV torso/leg histograms
  for robust cross-camera Re-ID embeddings.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from ultralytics import YOLO


# Lightweight ResNet18 feature extractor (CPU-friendly, 512-dim -> L2 normalized)
_RESNET_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((128, 64)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_RESNET_MODEL: Optional[nn.Module] = None


def _get_resnet_backbone() -> nn.Module:
    global _RESNET_MODEL
    if _RESNET_MODEL is None:
        try:
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception:
            backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        backbone.eval()
        _RESNET_MODEL = backbone
    return _RESNET_MODEL


class EntityDetector:
    """YOLOv8n + ByteTrack detector/tracker with motion-gated fallback for synthetic clips."""

    def __init__(self, weights: str = "yolov8n.pt"):
        self.yolo_model: Optional[YOLO] = None
        try:
            self.yolo_model = YOLO(weights)
        except Exception:
            self.yolo_model = None

        self.bg_subtractors: Dict[str, cv2.BackgroundSubtractorMOG2] = {}

    def _get_bg(self, cam_id: str) -> cv2.BackgroundSubtractorMOG2:
        if cam_id not in self.bg_subtractors:
            self.bg_subtractors[cam_id] = cv2.createBackgroundSubtractorMOG2(
                history=120, varThreshold=32, detectShadows=False
            )
        return self.bg_subtractors[cam_id]

    def detect_and_track_people(
        self, frame: np.ndarray, cam_id: str
    ) -> List[Tuple[int, int, int, int, float, Optional[int]]]:
        """
        Returns list of (x1, y1, x2, y2, confidence, bytetrack_id) for detected persons.
        Runs YOLOv8n + ByteTrack first; if 0 detections (e.g. stylized 2D synthetic testbench),
        falls back to motion-gated silhouette detection.
        """
        if self.yolo_model is not None:
            try:
                results = self.yolo_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=0.30,
                    verbose=False,
                )
                boxes = []
                for r in results:
                    if r.boxes is None:
                        continue
                    for b in r.boxes:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        conf = float(b.conf[0])
                        tid = int(b.id[0]) if b.id is not None else None
                        boxes.append((x1, y1, x2, y2, conf, tid))
                if boxes:
                    return boxes
            except Exception:
                pass

        # Motion-gated fallback for 2D synthetic testbench or extreme low-res
        work = frame.copy()
        work[:32, :] = 0
        bg = self._get_bg(cam_id)
        fg_mask = bg.apply(work)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 900:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh < 35 or bw > frame.shape[1] * 0.7:
                continue
            aspect = bh / max(1, bw)
            if 0.8 <= aspect <= 4.5:
                if "LAB_DOOR" in cam_id.upper():
                    dx1 = int(frame.shape[1] * 0.64)
                    if x >= dx1 and y <= int(frame.shape[0] * 0.25) and bw > 75:
                        continue
                boxes.append((x, y, x + bw, y + bh, 0.85, None))
        return boxes


def extract_appearance_embedding(
    norm_frame: np.ndarray, bbox: Tuple[int, int, int, int]
) -> np.ndarray:
    """
    Extract a hybrid Re-ID embedding combining:
    1. Lightweight ResNet18 deep visual features (512-dim, weighted 0.45)
    2. Color-normalized HSV Upper-Torso + Lower-Body spatial histograms (48-dim, weighted 0.55)
    """
    x1, y1, x2, y2 = bbox
    h, w = norm_frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = norm_frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
        return np.zeros(560, dtype=np.float32)

    # 1. ResNet18 backbone embedding
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = _RESNET_TRANSFORM(rgb_crop).unsqueeze(0)
    with torch.no_grad():
        resnet_feat = _get_resnet_backbone()(tensor).squeeze(0).numpy().astype(np.float32)
    resnet_feat /= (np.linalg.norm(resnet_feat) + 1e-6)

    # 2. Color-invariant HSV spatial histogram
    ch, cw = crop.shape[:2]
    mx = max(1, int(cw * 0.15))
    inner = crop[:, mx:cw - mx] if cw > 12 else crop
    mid_y = inner.shape[0] // 2
    upper = inner[:mid_y, :]
    lower = inner[mid_y:, :]

    hsv_up = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    hsv_lo = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
    h_up = cv2.calcHist([hsv_up], [0], None, [16], [0, 180]).flatten()
    s_up = cv2.calcHist([hsv_up], [1], None, [8], [0, 256]).flatten()
    h_lo = cv2.calcHist([hsv_lo], [0], None, [16], [0, 180]).flatten()
    s_lo = cv2.calcHist([hsv_lo], [1], None, [8], [0, 256]).flatten()

    hsv_feat = np.concatenate([h_up * 1.5, s_up, h_lo, s_lo * 0.8]).astype(np.float32)
    hsv_feat /= (np.linalg.norm(hsv_feat) + 1e-6)

    hybrid = np.concatenate([resnet_feat * 0.45, hsv_feat * 0.55]).astype(np.float32)
    return hybrid / (np.linalg.norm(hybrid) + 1e-6)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))


def detect_door_open_event(norm_frame: np.ndarray, cam_id: str) -> bool:
    """Detect physical Lab Door state change on CAM_LAB_DOOR."""
    if "LAB_DOOR" not in cam_id.upper():
        return False
    h, w = norm_frame.shape[:2]
    x1, y1, x2, y2 = int(w * 0.69), int(h * 0.24), int(w * 0.89), int(h * 0.66)
    roi = norm_frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < 70.0


def save_evidence_crop(
    raw_frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    crops_dir: str,
    crop_name: str,
) -> str:
    """Save a clean annotated evidence crop for Zero-Hallucination UI citations."""
    os.makedirs(crops_dir, exist_ok=True)
    x1, y1, x2, y2 = bbox
    h, w = raw_frame.shape[:2]
    pad = 14
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

    annotated = raw_frame.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    crop = annotated[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = raw_frame

    out_path = os.path.join(crops_dir, f"{crop_name}.jpg").replace("\\", "/")
    cv2.imwrite(out_path, crop)
    return out_path
