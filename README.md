# ChronoSight — Incident Timeline Reconstruction from Disjoint DVRs

> **HackAP Hackathon (Campus Vision AI) — Problem 7**  
> Grounded Intelligence Across Live Feeds & Stored CCTV Archives

## Overview
ChronoSight is a 3-tier, camera-agnostic Video AI pipeline that automatically reconstructs a unified chronological timeline from independent, unsynchronized DVR archives—compensating for **±5-minute clock drifts**, **2-second motion-clip gaps**, and **severe color balance mismatches** (fluorescent green vs. tungsten warm).

Every natural-language answer is strictly bound by a **Zero-Hallucination Policy**: every claim cites `[Camera_ID, Reconciled_Time, BBox, Evidence_Crop]`.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

1. Click **Generate Synthetic Disjoint DVR Clips** in the sidebar.
2. Click **Run 3-Tier Pipeline & Solve Clocks**.
3. Query the **Grounded LLM Forensic Chat** tab or inspect the **Ground-Truth Accuracy Benchmark**.
