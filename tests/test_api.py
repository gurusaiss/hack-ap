"""Unit tests for P2.9 FastAPI Service & RBAC Auth."""

import os
import httpx
import pytest

from src.api import app
from src.config import settings
from src.database import ChronoDatabase


@pytest.mark.asyncio
async def test_api_health_timeline_query_and_rbac(tmp_path, monkeypatch):
    db_path = os.path.join(str(tmp_path), "api.db")
    chroma_dir = os.path.join(str(tmp_path), "chroma")
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "chroma_dir", chroma_dir)
    monkeypatch.setattr(settings, "audit_log_path", os.path.join(str(tmp_path), "audit.jsonl"))

    ChronoDatabase(db_path, chroma_dir=chroma_dir)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Viewer can read timeline and offsets
        assert (await client.get("/timeline", headers={"X-API-Key": settings.api_key_viewer})).status_code == 200
        assert (await client.get("/offsets", headers={"X-API-Key": settings.api_key_viewer})).status_code == 200

        # Viewer cannot trigger admin /ingest (403)
        assert (await client.post("/ingest", json={}, headers={"X-API-Key": settings.api_key_viewer})).status_code == 403

        # Investigator can run /query
        q_resp = await client.post(
            "/query",
            json={"question": "What is the recipe for chocolate cake?"},
            headers={"X-API-Key": settings.api_key_investigator},
        )
        assert q_resp.status_code == 200
        assert q_resp.json()["answer"] == "No evidence found."
