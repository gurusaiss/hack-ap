"""
Tier 2 (Persistence & Vectors): SQLite + ChromaDB.
- SQLite stores structured spatiotemporal events and DVR clock offsets.
- ChromaDB stores 560-dim visual Re-ID embeddings + event metadata for vector similarity retrieval.
"""

import os
import sqlite3
from enum import Enum
from typing import Dict, List, Optional

import chromadb


class EventType(str, Enum):
    DOOR_OPEN = "DOOR_OPEN"
    PERSON_ENTER = "PERSON_ENTER"
    PERSON_EXIT = "PERSON_EXIT"
    PERSON_SEEN = "PERSON_SEEN"
    LIVE_DETECTION = "LIVE_DETECTION"


class ChronoDatabase:
    def __init__(self, db_path: str, chroma_dir: Optional[str] = None):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()

        if chroma_dir is None:
            chroma_dir = os.path.join(os.path.dirname(db_path), "chroma_store")
        os.makedirs(chroma_dir, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.vector_col = self.chroma_client.get_or_create_collection(
            name="chronosight_visual_events",
            metadata={"hnsw:space": "cosine"},
        )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS clock_offsets (
                    camera_id TEXT PRIMARY KEY,
                    estimated_offset_sec REAL NOT NULL,
                    color_profile TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reconciled_time TEXT NOT NULL,
                    raw_dvr_time TEXT NOT NULL,
                    offset_sec REAL NOT NULL,
                    entity_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    bbox TEXT NOT NULL,
                    crop_path TEXT NOT NULL,
                    confidence REAL DEFAULT 0.85,
                    mode TEXT DEFAULT 'archive'
                );

                CREATE INDEX IF NOT EXISTS idx_events_time ON events(reconciled_time);
                CREATE INDEX IF NOT EXISTS idx_events_entity ON events(entity_id);
                CREATE INDEX IF NOT EXISTS idx_events_cam ON events(camera_id);
                """
            )

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM clock_offsets")
        try:
            self.chroma_client.delete_collection("chronosight_visual_events")
        except Exception:
            pass
        self.vector_col = self.chroma_client.get_or_create_collection(
            name="chronosight_visual_events",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_clock_offsets(self, offsets: Dict[str, float], updated_at: str) -> None:
        with self._connect() as conn:
            for cam_id, off in offsets.items():
                conn.execute(
                    """
                    INSERT INTO clock_offsets (camera_id, estimated_offset_sec, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(camera_id) DO UPDATE SET
                        estimated_offset_sec = excluded.estimated_offset_sec,
                        updated_at = excluded.updated_at
                    """,
                    (cam_id, off, updated_at),
                )

    def insert_events(self, events: List[Dict]) -> None:
        if not events:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO events (
                    reconciled_time, raw_dvr_time, offset_sec, entity_id,
                    event_type, camera_id, zone_id, bbox, crop_path, confidence, mode
                ) VALUES (
                    :reconciled_time, :raw_dvr_time, :offset_sec, :entity_id,
                    :event_type, :camera_id, :zone_id, :bbox, :crop_path, :confidence, :mode
                )
                """,
                events,
            )

        # Also index visual embeddings into ChromaDB when present
        ids, embeddings, metadatas, documents = [], [], [], []
        for idx, ev in enumerate(events):
            emb = ev.get("embedding")
            if emb is not None:
                ids.append(f"ev_{ev['camera_id']}_{ev['reconciled_time']}_{idx}")
                embeddings.append(emb.tolist() if hasattr(emb, "tolist") else list(emb))
                metadatas.append({
                    "reconciled_time": ev["reconciled_time"],
                    "entity_id": ev["entity_id"],
                    "event_type": ev["event_type"],
                    "camera_id": ev["camera_id"],
                    "crop_path": ev["crop_path"],
                })
                documents.append(
                    f"{ev['reconciled_time']} {ev['entity_id']} {ev['event_type']} at {ev['camera_id']}"
                )
        if ids:
            self.vector_col.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )

    def get_clock_offsets(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM clock_offsets ORDER BY camera_id").fetchall()
            return [dict(r) for r in rows]

    def get_timeline(self, limit: int = 200) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY reconciled_time ASC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_vector_count(self) -> int:
        try:
            return self.vector_col.count()
        except Exception:
            return 0

    def query_similar_visual_events(self, query_embedding: List[float], top_k: int = 6) -> List[Dict]:
        """Query ChromaDB for visually similar entity sightings across cameras."""
        if self.get_vector_count() == 0:
            return []
        res = self.vector_col.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.get_vector_count()),
        )
        matches = []
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        for i, mid in enumerate(ids):
            meta = dict(metas[i]) if i < len(metas) else {}
            dist = float(dists[i]) if i < len(dists) else 1.0
            meta["similarity"] = round(max(0.0, 1.0 - dist), 3)
            meta["vector_id"] = mid
            matches.append(meta)
        return matches

    def run_readonly_sql(self, sql: str, params: tuple = ()) -> List[Dict]:
        import re
        from pathlib import Path

        clean = sql.strip().rstrip(";").strip()
        if ";" in clean or "--" in clean or "/*" in clean or "*/" in clean:
            raise ValueError("Multiple statements or SQL comments are not permitted.")
        if not re.match(r"^select\b", clean, re.I):
            raise ValueError("Only SELECT queries are permitted.")
        if re.search(
            r"\b(pragma|attach|detach|insert|update|delete|drop|alter|create|replace|vacuum|load_extension|"
            r"sqlite_master|sqlite_schema|sqlite_temp_master|clock_offsets)\b",
            clean,
            re.I,
        ):
            raise ValueError("Forbidden SQL keyword or internal table.")

        # Optional sqlglot AST validation when available
        try:
            import sqlglot
            from sqlglot import exp

            parsed = sqlglot.parse(clean, read="sqlite")
            if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
                raise ValueError("Only a single SELECT statement is permitted.")
            for tbl in parsed[0].find_all(exp.Table):
                if tbl.name.lower() != "events":
                    raise ValueError(f"Table `{tbl.name}` is not whitelisted.")
        except ImportError:
            pass

        tables = re.findall(r"\b(?:from|join)\s+([`\"'\[]?[a-zA-Z_][a-zA-Z0-9_]*[`\"'\]]?)", clean, re.I)
        normalized_tables = {t.strip("`\"'[]").lower() for t in tables}
        if not normalized_tables or not normalized_tables.issubset({"events"}):
            raise ValueError("Queries may only read from the events table.")
        if not re.search(r"\blimit\s+\d+\b", clean, re.I):
            clean = f"{clean} LIMIT 200"

        ro_uri = f"{Path(os.path.abspath(self.db_path)).as_uri()}?mode=ro"
        with sqlite3.connect(ro_uri, uri=True, timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(clean, params).fetchall()
            return [dict(r) for r in rows]
