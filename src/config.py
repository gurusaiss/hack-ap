"""
P2.12: Centralized .env-based Configuration via pydantic-settings & Structured JSON Logging.
"""

import json
import logging
import os
from datetime import datetime
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ChronoSight"
    environment: str = "production"
    db_path: str = os.path.join("data", "chronosight.db")
    chroma_dir: str = os.path.join("data", "chroma_store")
    archive_dir: str = os.path.join("data", "dvr_archives")
    crops_dir: str = os.path.join("data", "crops")
    audit_log_path: str = os.path.join("data", "query_audit_log.jsonl")
    topology_path: str = os.path.join("config", "topology.yaml")

    # Privacy & retention
    blur_faces_in_crops: bool = True
    retention_days: int = 30

    # API Auth & Rate Limiting
    api_key_viewer: str = "chronosight-viewer-key"
    api_key_investigator: str = "chronosight-investigator-key"
    api_key_admin: str = "chronosight-admin-key"
    rate_limit_per_min: int = 60

    # Optional LLM
    groq_api_key: Optional[str] = None
    ollama_base_url: str = "http://localhost:11434"


settings = Settings()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        return json.dumps(payload)


def get_json_logger(name: str = "chronosight") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
