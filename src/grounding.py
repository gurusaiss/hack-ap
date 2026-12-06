"""
Tier 3: Zero-Hallucination Grounding Validator.
Verifies every cited row against SQLite (`events`) and disk (`crop_path`),
checks that every timestamp/count/entity claim in prose is backed by the query result,
and strips or flags any unverifiable claims.
"""

import os
import re
from typing import Dict, List, Tuple

from src.database import ChronoDatabase

_TIME_RE = re.compile(r"\b(\d{2}:\d{2}:\d{2})\b")
_ENTITY_RE = re.compile(r"\b(Person_\d+|DOOR_[A-Z0-9_]+|Live_Person_\d+|Live_ID_\d+)\b")
_COUNT_RE = re.compile(r"\b(\d+)\s+(?:events?|sightings?|people|persons?|cameras?|clips?|times?)\b", re.IGNORECASE)


def validate_citation(citation: Dict, db: ChronoDatabase) -> Tuple[bool, str]:
    """
    Verify a single citation exists in SQLite `events` with matching
    camera_id, reconciled_time, bbox, and an existing crop file on disk.
    """
    cam_id = str(citation.get("camera_id", ""))
    rec_time = str(citation.get("reconciled_time", ""))
    bbox = str(citation.get("bbox", ""))
    crop_path = str(citation.get("crop_path", ""))

    if not cam_id or not rec_time or not bbox:
        return False, "Missing camera_id, reconciled_time, or bbox."

    if not crop_path or not os.path.exists(crop_path):
        return False, f"Crop file does not exist: {crop_path}"

    rows = db.run_readonly_sql(
        "SELECT id FROM events "
        "WHERE camera_id = ? AND reconciled_time = ? AND bbox = ? LIMIT 1",
        params=(cam_id, rec_time, bbox),
    )
    if not rows:
        return False, f"No matching SQLite row for ({cam_id}, {rec_time}, {bbox})."

    return True, "OK"


def validate_answer_grounding(
    answer_text: str,
    citations: List[Dict],
    db: ChronoDatabase,
) -> Dict:
    """
    Validate both cited rows and prose claims against SQLite + disk.
    - If zero verified citations remain, returns 'No evidence found.'
    - Strips/flags any prose lines containing unverified timestamps, entities, or counts.
    """
    if not citations:
        return {
            "valid": True,
            "answer": "No evidence found.",
            "verified_citations": [],
            "dropped_citations": [],
            "unverified_claims": [],
            "citation_validity_rate": 1.0,
        }

    verified_citations: List[Dict] = []
    dropped_citations: List[Dict] = []

    for cit in citations:
        ok, reason = validate_citation(cit, db)
        if ok:
            verified_citations.append(cit)
        else:
            dropped = dict(cit)
            dropped["_drop_reason"] = reason
            dropped_citations.append(dropped)

    citation_validity_rate = round(
        len(verified_citations) / max(1, len(citations)), 4
    )

    if not verified_citations:
        return {
            "valid": False,
            "answer": "No evidence found.",
            "verified_citations": [],
            "dropped_citations": dropped_citations,
            "unverified_claims": ["All citations failed database or crop verification."],
            "citation_validity_rate": 0.0,
        }

    allowed_times = set()
    allowed_entities = set()
    for c in verified_citations:
        rt = str(c.get("reconciled_time", ""))
        dt = str(c.get("raw_dvr_time", ""))
        if len(rt) >= 19:
            allowed_times.add(rt[11:19])
        if len(dt) >= 19:
            allowed_times.add(dt[11:19])
        if c.get("entity_id"):
            allowed_entities.add(str(c["entity_id"]))

    allowed_counts = {
        len(verified_citations),
        len(allowed_entities),
        len({c.get("camera_id") for c in verified_citations}),
    }

    unverified_claims: List[str] = []
    cleaned_lines: List[str] = []

    for line in answer_text.splitlines():
        line_bad = False

        for t_match in _TIME_RE.findall(line):
            if t_match not in allowed_times:
                unverified_claims.append(f"Unverified timestamp `{t_match}`")
                line_bad = True

        for e_match in _ENTITY_RE.findall(line):
            if e_match not in allowed_entities:
                unverified_claims.append(f"Unverified entity `{e_match}`")
                line_bad = True

        for c_match in _COUNT_RE.findall(line):
            cnt = int(c_match)
            if cnt not in allowed_counts and cnt > len(verified_citations):
                unverified_claims.append(f"Unverified count `{cnt}`")
                line_bad = True

        if not line_bad:
            cleaned_lines.append(line)

    cleaned_answer = "\n".join(cleaned_lines).strip()
    if not cleaned_answer:
        cleaned_answer = "No evidence found."

    return {
        "valid": len(dropped_citations) == 0 and len(unverified_claims) == 0,
        "answer": cleaned_answer,
        "verified_citations": verified_citations,
        "dropped_citations": dropped_citations,
        "unverified_claims": unverified_claims,
        "citation_validity_rate": citation_validity_rate,
    }
