"""
P1.8: Forensic Evidence Export (ZIP with crops + SHA-256 source hashes + offsets)
and Append-Only Query Audit Log.
"""

import csv
import glob
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime
from typing import Dict, List

SOFTWARE_VERSION = "1.2.0-hardened"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_query_audit_log(
    log_path: str,
    question: str,
    engine: str,
    sql: str,
    citation_count: int,
    citation_validity_rate: float,
    answer: str,
) -> Dict:
    """Append an immutable JSONL audit record for every forensic query."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "software_version": SOFTWARE_VERSION,
        "question": question,
        "engine": engine,
        "sql": sql,
        "citation_count": citation_count,
        "citation_validity_rate": citation_validity_rate,
        "answer_preview": answer[:300],
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def build_evidence_zip_bytes(
    offsets: List[Dict],
    timeline: List[Dict],
    archive_dir: str,
) -> bytes:
    """
    Build a self-contained forensic ZIP bundle containing:
    - timeline.csv ([Reconciled_Time, Entity_ID, Event_Type, Camera_ID, BBox, Raw_DVR_Time])
    - offsets_with_confidence.json
    - manifest_hashes.json (SHA-256 of source videos, software_version, generated_at)
    - crops/*.jpg (all referenced evidence crops)
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. timeline.csv
        csv_buf = io.StringIO()
        writer = csv.DictWriter(
            csv_buf,
            fieldnames=["Reconciled_Time", "Entity_ID", "Event_Type", "Camera_ID", "BBox", "Raw_DVR_Time"],
        )
        writer.writeheader()
        for ev in timeline:
            writer.writerow({
                "Reconciled_Time": ev.get("reconciled_time", ""),
                "Entity_ID": ev.get("entity_id", ""),
                "Event_Type": ev.get("event_type", ""),
                "Camera_ID": ev.get("camera_id", ""),
                "BBox": ev.get("bbox", ""),
                "Raw_DVR_Time": ev.get("raw_dvr_time", ""),
            })
        zf.writestr("timeline.csv", csv_buf.getvalue())

        # 2. offsets_with_confidence.json
        zf.writestr("offsets_with_confidence.json", json.dumps(offsets, indent=2, default=str))

        # 3. SHA-256 hashes of source videos
        video_hashes = {}
        if archive_dir and os.path.exists(archive_dir):
            for vp in sorted(glob.glob(os.path.join(archive_dir, "*.mp4")) + glob.glob(os.path.join(archive_dir, "*.avi"))):
                video_hashes[os.path.basename(vp)] = sha256_file(vp)

        manifest_meta = {
            "software_version": SOFTWARE_VERSION,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_video_sha256": video_hashes,
            "total_events": len(timeline),
        }
        zf.writestr("manifest_hashes.json", json.dumps(manifest_meta, indent=2))

        # 4. Evidence crops
        added_crops = set()
        for ev in timeline:
            cp = ev.get("crop_path", "")
            if cp and os.path.exists(cp) and cp not in added_crops:
                added_crops.add(cp)
                zf.write(cp, arcname=os.path.join("crops", os.path.basename(cp)))

    buf.seek(0)
    return buf.getvalue()
