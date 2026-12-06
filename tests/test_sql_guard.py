"""Unit tests for P1.7 Read-Only SQL Guard & Injection Defense."""

import os
import pytest

from src.database import ChronoDatabase


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT * FROM events; DROP TABLE events",
        "PRAGMA table_info(events)",
        "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
        "UPDATE events SET entity_id = 'HACKED'",
        "DELETE FROM events",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM clock_offsets",
        "SELECT * FROM events -- inline comment",
        "SELECT * FROM events /* block comment */",
        "SELECT * FROM events UNION SELECT 1,2,3 FROM sqlite_schema",
    ],
)
def test_sql_injection_attempts_blocked(tmp_path, bad_sql):
    db = ChronoDatabase(os.path.join(str(tmp_path), "guard.db"), chroma_dir=os.path.join(str(tmp_path), "chroma"))
    with pytest.raises(ValueError):
        db.run_readonly_sql(bad_sql)


def test_valid_select_with_ro_uri(tmp_path):
    db = ChronoDatabase(os.path.join(str(tmp_path), "guard.db"), chroma_dir=os.path.join(str(tmp_path), "chroma"))
    rows = db.run_readonly_sql("SELECT * FROM events ORDER BY reconciled_time ASC")
    assert isinstance(rows, list)
