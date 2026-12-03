"""
Production FastAPI Service for ChronoSight.
Exposes REST endpoints for:
- GET /health
- POST /process-archive
- GET /timeline
- GET /offsets
- POST /query
"""

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.database import ChronoDatabase
from src.pipeline import process_dvr_archive
from src.query_engine import answer_forensic_query

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(BASE_DIR, "data", "dvr_archives")
CROPS_DIR = os.path.join(BASE_DIR, "data", "crops")
DB_PATH = os.path.join(BASE_DIR, "data", "chronosight.db")

app = FastAPI(title="ChronoSight Forensic Video AI API", version="1.0.0")
db = ChronoDatabase(DB_PATH)


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "events_indexed": len(db.get_timeline(limit=1000)),
        "vectors_indexed": db.get_vector_count(),
    }


@app.get("/offsets")
def get_offsets():
    return {"offsets": db.get_clock_offsets()}


@app.get("/timeline")
def get_timeline(limit: int = 100):
    return {"timeline": db.get_timeline(limit=limit)}


@app.post("/process-archive")
def run_archive():
    if not os.path.exists(ARCHIVE_DIR):
        raise HTTPException(status_code=404, detail="Archive directory not found")
    stats = process_dvr_archive(ARCHIVE_DIR, db, CROPS_DIR)
    return stats


@app.post("/query")
def query_timeline(req: QueryRequest):
    return answer_forensic_query(req.question, db)
