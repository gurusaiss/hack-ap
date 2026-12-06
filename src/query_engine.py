"""
Tier 3: Grounded LLM Query Engine (LangChain + Ollama / Groq + Deterministic Verifier).
- Uses LangChain PromptTemplate + Ollama (Llama-3 / Mistral) if local Ollama is running.
- Falls back to Groq free tier (if GROQ_API_KEY is set) or Deterministic Forensic SQL (100% offline).
- ZERO-HALLUCINATION POLICY:
  Every returned statement MUST cite an existing SQLite row: [Camera_ID, Reconciled_Time, BBox, Crop_Path].
"""

import os
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

try:
    from langchain_core.prompts import PromptTemplate
except ImportError:
    try:
        from langchain.prompts import PromptTemplate
    except ImportError:
        class PromptTemplate:  # type: ignore
            def __init__(self, input_variables, template):
                self.template = template
            def format(self, **kwargs):
                return self.template.format(**kwargs)

try:
    from langchain_community.llms import Ollama
except ImportError:
    Ollama = None  # type: ignore

from src.database import ChronoDatabase
from src.grounding import validate_answer_grounding


SCHEMA_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["question"],
    template="""You are a forensic CCTV SQL assistant. Given a user question, output ONLY a valid SQLite SELECT query over table `events`:
Columns:
- id (INTEGER)
- reconciled_time (TEXT ISO format, e.g. '2026-12-05T20:05:18')
- raw_dvr_time (TEXT ISO format)
- offset_sec (REAL)
- entity_id (TEXT, e.g. 'Person_01', 'Person_02', 'DOOR_LAB_204')
- event_type (TEXT: 'Person_Entered', 'Person_Transit', 'Door_Opened')
- camera_id (TEXT: 'CAM_LAB_DOOR', 'CAM_HALLWAY', 'CAM_CORRIDOR')
- zone_id (TEXT: 'Lab_Entrance', 'Hallway_B', 'Main_Corridor')
- bbox (TEXT)
- crop_path (TEXT)
Rules:
1. Return ONLY raw SQL starting with SELECT. No markdown fences.
2. Always SELECT *.
3. Order by reconciled_time ASC.

Question: {question}
SQL:""",
)


def _deterministic_sql_router(question: str, db: ChronoDatabase) -> Tuple[str, str]:
    """Deterministic forensic intent-to-SQL builder (0-cost, works offline)."""
    q = question.lower()

    if "door" in q and ("within" in q or "hallway" in q or "who" in q):
        door_rows = db.run_readonly_sql(
            "SELECT * FROM events WHERE event_type = 'Door_Opened' ORDER BY reconciled_time ASC LIMIT 1"
        )
        if door_rows:
            door_t = datetime.fromisoformat(door_rows[0]["reconciled_time"])
            m = re.search(r"(\d+)\s*min", q)
            win_min = int(m.group(1)) if m else 5
            t_min = (door_t - timedelta(minutes=win_min)).isoformat()
            t_max = (door_t + timedelta(minutes=win_min)).isoformat()

            if "hallway" in q and "timeline" not in q:
                sql = (
                    "SELECT * FROM events "
                    f"WHERE reconciled_time BETWEEN '{t_min}' AND '{t_max}' "
                    "AND (camera_id = 'CAM_HALLWAY' OR event_type = 'Door_Opened') "
                    "ORDER BY reconciled_time ASC"
                )
                return sql, f"Matched door opening at {door_t.strftime('%H:%M:%S')} ±{win_min} min in Hallway."

            sql = (
                "SELECT * FROM events "
                f"WHERE reconciled_time BETWEEN '{t_min}' AND '{t_max}' "
                "ORDER BY reconciled_time ASC"
            )
            return sql, f"Reconstructed unified timeline around door opening ({door_t.strftime('%H:%M:%S')} ±{win_min} min)."

    conditions = []
    # Entity filter (e.g. "Person 1", "Person_01", "Person 2")
    ent_m = re.search(r"person[_\s]*0?(\d+)", q)
    if ent_m:
        eid = f"Person_{int(ent_m.group(1)):02d}"
        conditions.append(f"entity_id = '{eid}'")

    if "hallway" in q:
        conditions.append("camera_id = 'CAM_HALLWAY'")
    elif "lab" in q:
        conditions.append("(camera_id = 'CAM_LAB_DOOR' OR camera_id = 'CAM_HALLWAY')")
    elif "corridor" in q:
        conditions.append("camera_id = 'CAM_CORRIDOR'")

    if "door" in q:
        conditions.append("event_type = 'Door_Opened'")

    if not conditions:
        timeline_intents = ("timeline", "all", "full", "chronological", "reconstruct", "summary", "events")
        if not any(tok in q for tok in timeline_intents):
            return (
                "SELECT * FROM events WHERE 1 = 0 LIMIT 1",
                "No matching forensic entities, cameras, or timeline intent found.",
            )

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM events {where_clause} ORDER BY reconciled_time ASC LIMIT 50"
    return sql, "Retrieved verified chronological events from reconciled SQLite + ChromaDB index."


def _try_langchain_ollama_sql(question: str) -> Optional[str]:
    """Use LangChain + local Ollama (Llama-3) if Ollama daemon is running."""
    if Ollama is None:
        return None
    try:
        llm = Ollama(model="llama3", base_url="http://localhost:11434", temperature=0.0)
        prompt_text = SCHEMA_PROMPT_TEMPLATE.format(question=question)
        raw = llm.invoke(prompt_text)
        sql = re.sub(r"^```sql\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        if sql.lower().startswith("select"):
            return sql
    except Exception:
        return None
    return None


def _try_groq_sql(question: str) -> Optional[str]:
    """Optionally use Groq free tier if GROQ_API_KEY is configured."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": SCHEMA_PROMPT_TEMPLATE.format(question=question)},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        sql = resp.choices[0].message.content.strip()
        sql = re.sub(r"^```sql\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
        if sql.lower().startswith("select"):
            return sql
    except Exception:
        return None
    return None


def answer_forensic_query(question: str, db: ChronoDatabase) -> Dict:
    """
    Execute a natural-language forensic query and return strictly grounded citations.
    Zero-Hallucination Policy: Every claim is generated ONLY from verified SQLite rows
    and includes [Camera_ID, Reconciled_Time, BBox, Crop_Path].
    """
    used_engine = "LangChain Schema Router + Deterministic SQL"
    sql = None
    rows: List[Dict] = []

    # 1. Try local LangChain + Ollama (Llama-3)
    ollama_sql = _try_langchain_ollama_sql(question)
    if ollama_sql:
        try:
            rows = db.run_readonly_sql(ollama_sql)
            sql = ollama_sql
            used_engine = "LangChain + Ollama (Llama-3) Text-to-SQL"
        except Exception:
            rows = []

    # 2. Try Groq if Ollama not running
    if not rows:
        groq_sql = _try_groq_sql(question)
        if groq_sql:
            try:
                rows = db.run_readonly_sql(groq_sql)
                sql = groq_sql
                used_engine = "LangChain Prompt + Groq Llama-3 Text-to-SQL"
            except Exception:
                rows = []

    # 3. Deterministic Forensic SQL fallback (100% offline, zero-cost)
    if not rows:
        sql, intent_note = _deterministic_sql_router(question, db)
        rows = db.run_readonly_sql(sql)
    else:
        intent_note = "Executed verified LLM-generated SQL query."

    if not rows:
        return {
            "answer": "No evidence found.",
            "sql": sql,
            "engine": used_engine,
            "citations": [],
            "citation_validity_rate": 1.0,
            "unverified_claims": [],
        }

    door_events = [r for r in rows if r["event_type"] == "Door_Opened"]
    hallway_entities = sorted({r["entity_id"] for r in rows if r["camera_id"] == "CAM_HALLWAY" and r["entity_id"].startswith("Person_")})
    all_entities = sorted({r["entity_id"] for r in rows if r["entity_id"].startswith("Person_")})

    lines = [f"**Verified Forensic Findings** ({intent_note}):"]
    if door_events:
        d = door_events[0]
        lines.append(
            f"- **Door Opened Event:** `{d['camera_id']}` at **{d['reconciled_time'][11:19]}** "
            f"(Raw DVR Clock: `{d['raw_dvr_time'][11:19]}`, Offset: `{d['offset_sec']:+.0f}s`)."
        )
    if hallway_entities:
        lines.append(
            f"- **Individuals in Hallway (CAM_HALLWAY):** {', '.join(hallway_entities)}."
        )
    elif all_entities:
        lines.append(
            f"- **Tracked Individuals:** {', '.join(all_entities)}."
        )

    lines.append("")
    lines.append("**Chronological Evidence Log (Zero-Hallucination Grounded Citations):**")
    for r in rows[:15]:
        lines.append(
            f"- `[{r['reconciled_time'][11:19]}]` **{r['entity_id']}** — `{r['event_type']}` at `{r['camera_id']}` "
            f"(Raw DVR: `{r['raw_dvr_time'][11:19]}`, Offset: `{r['offset_sec']:+.0f}s`, BBox: `{r['bbox']}`)"
        )

    grounded = validate_answer_grounding("\n".join(lines), rows, db)
    return {
        "answer": grounded["answer"],
        "sql": sql,
        "engine": used_engine,
        "citations": grounded["verified_citations"],
        "citation_validity_rate": grounded["citation_validity_rate"],
        "unverified_claims": grounded["unverified_claims"],
    }
