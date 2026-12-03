"""
ChronoSight — Incident Timeline Reconstruction from Disjoint DVRs
HackAP Hackathon (Campus Vision AI) — Problem 7
Production Streamlit Forensic & Live Dashboard
"""

import glob
import json
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.database import ChronoDatabase
from src.dvr_simulator import generate_synthetic_dvr_dataset
from src.pipeline import process_dvr_archive, process_live_frame_batch
from src.preprocess import preprocess_frame
from src.query_engine import answer_forensic_query
from src.tracker_reid import extract_appearance_embedding

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(BASE_DIR, "data", "dvr_archives")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploaded_archives")
CROPS_DIR = os.path.join(BASE_DIR, "data", "crops")
DB_PATH = os.path.join(BASE_DIR, "data", "chronosight.db")

st.set_page_config(
    page_title="ChronoSight | Disjoint DVR Timeline Reconstruction",
    page_icon="🕒",
    layout="wide",
)

db = ChronoDatabase(DB_PATH)

# Auto-bootstrap demo dataset on first launch if DB is empty
if not db.get_timeline(limit=1) and not os.path.exists(ARCHIVE_DIR):
    generate_synthetic_dvr_dataset(ARCHIVE_DIR)
    process_dvr_archive(ARCHIVE_DIR, db, CROPS_DIR)

st.title("🕒 ChronoSight — Disjoint DVR Incident Timeline Reconstruction")
st.caption(
    "HackAP Problem 7 | Grounded Intelligence Across Live Feeds & Stored CCTV Archives | "
    "Zero-Hallucination Policy: [Camera_ID, Reconciled_Time, Bounding_Box, Crop]"
)

# Sidebar Controls
with st.sidebar:
    st.header("1. DVR Archive Source")
    source_mode = st.radio(
        "Choose DVR Input:",
        ["Synthetic Benchmark Archives", "Upload Custom DVR Clips (.mp4/.avi)"],
    )

    active_dir = ARCHIVE_DIR
    if source_mode == "Synthetic Benchmark Archives":
        if st.button("🎬 Regenerate Disjoint DVR Clips", use_container_width=True):
            with st.spinner("Generating degraded, desynchronized DVR clips..."):
                manifest = generate_synthetic_dvr_dataset(ARCHIVE_DIR)
            st.success(f"Generated {len(manifest['clips'])} clips (±5m shifts, 2s gaps, color casts).")
    else:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        uploaded = st.file_uploader(
            "Upload 2+ Disjoint DVR Clips", type=["mp4", "avi"], accept_multiple_files=True
        )
        if uploaded:
            for uf in uploaded:
                with open(os.path.join(UPLOAD_DIR, uf.name), "wb") as f:
                    f.write(uf.read())
            st.success(f"Saved {len(uploaded)} clips to uploaded_archives.")
        active_dir = UPLOAD_DIR

    if st.button("⚙️ Run 3-Tier Pipeline & Solve Clocks", type="primary", use_container_width=True):
        if active_dir == ARCHIVE_DIR and (not os.path.exists(ARCHIVE_DIR) or not os.listdir(ARCHIVE_DIR)):
            generate_synthetic_dvr_dataset(ARCHIVE_DIR)
        with st.spinner("Running YOLOv8n + ByteTrack + ResNet18 + Clock-Offset Solver..."):
            stats = process_dvr_archive(active_dir, db, CROPS_DIR)
        st.success(
            f"Processed {stats['clips_processed']} clips | "
            f"Stitched {stats['tracklets_stitched']} tracks | "
            f"Indexed {stats['events_indexed']} events & {stats['vectors_indexed']} ChromaDB vectors!"
        )

    st.divider()
    st.header("2. Grounded LLM Settings")
    groq_key = st.text_input("Groq API Key (optional free tier)", type="password")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    st.caption(
        "**Active Stack:** YOLOv8n + ByteTrack • ResNet18 Re-ID • "
        "OpenCV + FFmpeg + Albumentations • SQLite + ChromaDB • LangChain + Ollama/SQL"
    )

tabs = st.tabs([
    "📊 Reconciled Timeline & Clock Sync",
    "💬 Grounded LLM & Visual Search",
    "📡 Live Feed Ingestion (Dual-Mode)",
    "🎯 Ground-Truth Accuracy Benchmark",
])

# ----------------- TAB 1: RECONCILED TIMELINE -----------------
with tabs[0]:
    st.subheader("Automatic DVR Clock-Offset Reconciliation")
    offsets = db.get_clock_offsets()
    if offsets:
        cols = st.columns(len(offsets))
        for i, row in enumerate(offsets):
            with cols[i]:
                off_s = row["estimated_offset_sec"]
                st.metric(
                    label=f"📷 {row['camera_id']}",
                    value=f"{off_s:+.1f} sec",
                    delta="Reference Clock" if off_s == 0 else "Auto-Corrected",
                )
    else:
        st.warning("Click **Run 3-Tier Pipeline & Solve Clocks** in the sidebar to index DVR archives.")

    # Before vs After Color Balance Normalization Preview
    sample_clips = sorted(glob.glob(os.path.join(ARCHIVE_DIR, "*.mp4")))
    if sample_clips:
        with st.expander("🎨 Preprocessing Preview: Raw Color-Cast DVR Frame vs. Gray-World + Albumentations Normalized", expanded=False):
            p_cols = st.columns(min(3, len(sample_clips)))
            shown_cams = set()
            col_i = 0
            for cp in sample_clips:
                cname = os.path.basename(cp).split("_part")[0].rsplit("_", 2)[0]
                if cname in shown_cams or col_i >= 3:
                    continue
                shown_cams.add(cname)
                cap = cv2.VideoCapture(cp)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
                ret, raw_f = cap.read()
                cap.release()
                if ret:
                    norm_f = preprocess_frame(raw_f)
                    combined = np.hstack([raw_f, norm_f])
                    with p_cols[col_i]:
                        st.image(
                            combined[:, :, ::-1],
                            caption=f"{cname}: Left = Raw DVR Cast | Right = Normalized",
                            use_container_width=True,
                        )
                    col_i += 1

    st.divider()
    st.subheader("Unified Chronological Event Timeline")
    timeline = db.get_timeline(limit=200)
    if timeline:
        df = pd.DataFrame(timeline)[
            ["reconciled_time", "raw_dvr_time", "offset_sec", "entity_id", "event_type", "camera_id", "zone_id", "bbox"]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)

        exp1, exp2 = st.columns(2)
        with exp1:
            st.download_button(
                "⬇️ Export Forensic Timeline (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="chronosight_forensic_timeline.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp2:
            st.download_button(
                "⬇️ Export Forensic Timeline (JSON)",
                data=df.to_json(orient="records", indent=2).encode("utf-8"),
                file_name="chronosight_forensic_timeline.json",
                mime="application/json",
                use_container_width=True,
            )
    else:
        st.info("No events indexed yet.")

# ----------------- TAB 2: GROUNDED LLM & CHROMADB VISUAL SEARCH -----------------
with tabs[1]:
    st.subheader("Natural Language Forensic Query (Zero-Hallucination Policy)")
    default_q = (
        "Reconstruct the chronological timeline outside the lab between 8:00 PM and 10:00 PM. "
        "Who was in the hallway within 5 minutes of the door opening?"
    )
    query = st.text_area("Enter forensic query:", value=default_q, height=80)

    if st.button("🔍 Query Reconciled Timeline", type="primary"):
        res = answer_forensic_query(query, db)
        st.caption(f"Query Engine: `{res['engine']}` | SQL: `{res['sql']}`")
        st.markdown(res["answer"])

        citations = res.get("citations", [])
        if citations:
            st.divider()
            st.subheader("Verifiable Visual Evidence Crops `[Camera, Reconciled_Time, BBox]`")
            grid_cols = st.columns(4)
            for idx, cit in enumerate(citations[:12]):
                with grid_cols[idx % 4]:
                    cpath = cit["crop_path"]
                    if os.path.exists(cpath):
                        st.image(Image.open(cpath), use_container_width=True)
                    st.caption(
                        f"**{cit['entity_id']}** ({cit['event_type']})\n\n"
                        f"📷 `{cit['camera_id']}`\n\n"
                        f"🕒 `{cit['reconciled_time'][11:19]}` (Raw: `{cit['raw_dvr_time'][11:19]}`)"
                    )

    st.divider()
    st.subheader("🔎 ChromaDB Visual Crop Similarity Search (Cross-Camera Re-ID)")
    crop_files = sorted(glob.glob(os.path.join(CROPS_DIR, "*.jpg")))
    if crop_files:
        sel_crop = st.selectbox("Select an evidence crop to find visually similar sightings:", crop_files)
        if st.button("Search ChromaDB Vector Index"):
            img = cv2.imread(sel_crop)
            if img is not None:
                h, w = img.shape[:2]
                emb = extract_appearance_embedding(img, (0, 0, w, h))
                matches = db.query_similar_visual_events(emb.tolist(), top_k=4)
                mcols = st.columns(4)
                for idx, m in enumerate(matches):
                    with mcols[idx % 4]:
                        if os.path.exists(m.get("crop_path", "")):
                            st.image(Image.open(m["crop_path"]), use_container_width=True)
                        st.caption(
                            f"**{m.get('entity_id')}** | Sim: `{m.get('similarity')}`\n\n"
                            f"📷 `{m.get('camera_id')}` | 🕒 `{m.get('reconciled_time', '')[11:19]}`"
                        )

# ----------------- TAB 3: LIVE FEED INGESTION -----------------
with tabs[2]:
    st.subheader("Continuous Live Camera Feed Ingestion (Dual-Mode)")
    st.write("Supports live webcam (`0`), RTSP stream URL, or simulated live DVR stream.")
    col1, col2 = st.columns(2)
    with col1:
        default_live = sample_clips[0] if sample_clips else "0"
        live_src = st.text_input("Video Source (`0` for webcam, RTSP URL, or stream file)", value=default_live)
    with col2:
        live_cam = st.selectbox("Assign Camera ID", ["CAM_LAB_DOOR", "CAM_HALLWAY", "CAM_CORRIDOR"])

    if st.button("▶️ Capture & Index Live Feed Batch"):
        with st.spinner("Ingesting live frames via YOLOv8n + ByteTrack..."):
            events, previews = process_live_frame_batch(live_src, live_cam, db, CROPS_DIR, max_frames=20)
        if not previews:
            st.error("Could not open live source. Enter `0` for webcam or a valid `.mp4` stream path.")
        else:
            st.success(f"Captured {len(previews)} live frames & indexed {len(events)} live events.")
            pcols = st.columns(3)
            for idx, img in enumerate(previews[::7][:3]):
                with pcols[idx]:
                    st.image(img[:, :, ::-1], caption=f"Live Frame {idx+1}", use_container_width=True)

# ----------------- TAB 4: ACCURACY BENCHMARK -----------------
with tabs[3]:
    st.subheader("Clock-Offset Recovery Accuracy vs. Ground Truth")
    manifest_path = os.path.join(ARCHIVE_DIR, "ground_truth_manifest.json")
    if os.path.exists(manifest_path) and offsets:
        with open(manifest_path) as f:
            manifest = json.load(f)
        true_offsets = manifest["true_offsets_sec"]
        est_map = {r["camera_id"]: r["estimated_offset_sec"] for r in offsets}

        rows = []
        for cam, true_off in true_offsets.items():
            est_off = est_map.get(cam, 0.0)
            err = abs(true_off - est_off)
            rows.append({
                "Camera ID": cam,
                "True DVR Clock Shift (sec)": true_off,
                "ChronoSight Estimated Shift (sec)": est_off,
                "Absolute Error (sec)": round(err, 1),
            })
        st.table(pd.DataFrame(rows))
    else:
        st.info("Generate synthetic DVR clips and run the pipeline to view the ground-truth accuracy benchmark.")
