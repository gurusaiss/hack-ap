"""
P2.9: Production FastAPI Service with Background Workers, API-Key RBAC, and Rate Limiting.
Endpoints: /health, /ingest, /jobs/{id}, /timeline, /query, /offsets
"""

import time
import uuid
from collections import defaultdict
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from src.config import get_json_logger, settings
from src.database import ChronoDatabase
from src.export import append_query_audit_log
from src.pipeline import process_dvr_archive
from src.query_engine import answer_forensic_query

logger = get_json_logger("chronosight.api")
app = FastAPI(title="ChronoSight Forensic Video AI API", version="1.2.0")

_JOBS: Dict[str, Dict] = {}
_RATE_BUCKETS: Dict[str, List[float]] = defaultdict(list)

_ROLE_MAP = {
    settings.api_key_viewer: "viewer",
    settings.api_key_investigator: "investigator",
    settings.api_key_admin: "admin",
}
_ROLE_RANK = {"viewer": 1, "investigator": 2, "admin": 3}


def _get_db() -> ChronoDatabase:
    return ChronoDatabase(settings.db_path, chroma_dir=settings.chroma_dir)


def require_role(min_role: str):
    def _dep(request: Request, x_api_key: Optional[str] = Header(default=None)) -> str:
        key = x_api_key or settings.api_key_viewer
        role = _ROLE_MAP.get(key)
        if role is None or _ROLE_RANK[role] < _ROLE_RANK[min_role]:
            raise HTTPException(status_code=403, detail="Insufficient API key permissions.")

        now = time.time()
        bucket = [t for t in _RATE_BUCKETS[key] if now - t < 60.0]
        if len(bucket) >= settings.rate_limit_per_min:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")
        bucket.append(now)
        _RATE_BUCKETS[key] = bucket
        logger.info(f"API {request.method} {request.url.path} role={role}")
        return role

    return _dep


class IngestRequest(BaseModel):
    archive_dir: Optional[str] = None
    target_fps: float = 4.0


class QueryRequest(BaseModel):
    question: str


def _run_ingest_job(job_id: str, archive_dir: str, target_fps: float) -> None:
    _JOBS[job_id]["status"] = "running"
    try:
        db = _get_db()
        stats = process_dvr_archive(archive_dir, db, settings.crops_dir, target_fps=target_fps)
        _JOBS[job_id]["status"] = "completed"
        _JOBS[job_id]["result"] = stats
    except Exception as exc:
        _JOBS[job_id]["status"] = "failed"
        _JOBS[job_id]["error"] = str(exc)


@app.get("/health")
def health():
    db = _get_db()
    return {
        "status": "ok",
        "events_indexed": len(db.get_timeline(limit=1000)),
        "vectors_indexed": db.get_vector_count(),
    }


@app.post("/ingest")
def ingest(
    req: IngestRequest,
    background_tasks: BackgroundTasks,
    _role: str = Depends(require_role("admin")),
):
    job_id = str(uuid.uuid4())
    target_dir = req.archive_dir or settings.archive_dir
    _JOBS[job_id] = {"job_id": job_id, "status": "queued", "archive_dir": target_dir}
    background_tasks.add_task(_run_ingest_job, job_id, target_dir, req.target_fps)
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, _role: str = Depends(require_role("viewer"))):
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return _JOBS[job_id]


@app.get("/timeline")
def get_timeline(limit: int = 200, _role: str = Depends(require_role("viewer"))):
    db = _get_db()
    return {"events": db.get_timeline(limit=limit)}


@app.get("/offsets")
def get_offsets(_role: str = Depends(require_role("viewer"))):
    db = _get_db()
    return {"offsets": db.get_clock_offsets()}


@app.post("/query")
def query_forensic(req: QueryRequest, _role: str = Depends(require_role("investigator"))):
    db = _get_db()
    res = answer_forensic_query(req.question, db)
    append_query_audit_log(
        log_path=settings.audit_log_path,
        question=req.question,
        engine=res.get("engine", ""),
        sql=res.get("sql", ""),
        citation_count=len(res.get("citations", [])),
        citation_validity_rate=res.get("citation_validity_rate", 1.0),
        answer=res.get("answer", ""),
    )
    return res
