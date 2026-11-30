"""
DiaPredict-X: Assessment History & Storage Engine
Module: src/assessment_history.py

Provides SQLite persistence for anonymous What-If simulation records:
- Anonymous assessment ID generation (UUID4).
- Stores baseline questionnaire inputs and model probabilities.
- Stores modified simulation inputs and scenario probabilities.
- Records changed features, probability deltas, and audit timestamps.
- Zero Personal Identifiable Information (PII) stored.
"""

import os
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _resolve_default_db_path() -> str:
    """
    Resolves the SQLite database path with full serverless filesystem resilience.
    - Uses DIAPREDICT_DB_PATH environment variable if specified.
    - Uses /tmp/assessment_history.db in serverless/read-only environments (Vercel, AWS Lambda),
      copying existing seed data if available.
    - Otherwise uses local data/assessment_history.db.
    """
    if os.environ.get("DIAPREDICT_DB_PATH"):
        return os.environ["DIAPREDICT_DB_PATH"]

    local_db = os.path.join(BASE_DIR, "data", "assessment_history.db")
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        tmp_db = os.path.join("/tmp", "assessment_history.db")
        if not os.path.exists(tmp_db) and os.path.exists(local_db):
            try:
                import shutil
                shutil.copyfile(local_db, tmp_db)
            except Exception:
                pass
        return tmp_db

    return local_db


DEFAULT_DB_PATH = _resolve_default_db_path()


def _json_serialize(obj: Any) -> str:
    """Serializes objects to JSON, handling numpy integers, floats, and dates."""
    def _converter(o):
        if isinstance(o, (np.integer, int)):
            return int(o)
        elif isinstance(o, (np.floating, float)):
            return float(o)
        elif isinstance(o, (np.ndarray, list)):
            return [_converter(x) for x in o]
        elif isinstance(o, dict):
            return {k: _converter(v) for k, v in o.items()}
        return str(o)
    return json.dumps(obj, default=_converter)
def get_db_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Creates a database connection with dictionary-like row access."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initializes the SQLite schema for assessment history."""
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS assessment_history (
                assessment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                baseline_inputs TEXT NOT NULL,
                baseline_probability REAL NOT NULL,
                baseline_prediction TEXT NOT NULL,
                modified_inputs TEXT,
                modified_probability REAL,
                modified_prediction TEXT,
                probability_delta REAL,
                changed_features TEXT,
                notes TEXT
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_assessment_created_at ON assessment_history(created_at)")
        conn.commit()


def save_assessment(
    baseline_inputs: Dict[str, Any],
    baseline_probability: float,
    baseline_prediction: str,
    modified_inputs: Optional[Dict[str, Any]] = None,
    modified_probability: Optional[float] = None,
    modified_prediction: Optional[str] = None,
    changed_features: Optional[Dict[str, Any]] = None,
    notes: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH
) -> str:
    """
    Saves an anonymous assessment and what-if simulation to SQLite.
    Returns the unique assessment_id.
    """
    init_db(db_path)
    assessment_id = f"DIA-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    delta = None
    if modified_probability is not None:
        delta = round(modified_probability - baseline_probability, 4)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO assessment_history (
                assessment_id, created_at,
                baseline_inputs, baseline_probability, baseline_prediction,
                modified_inputs, modified_probability, modified_prediction,
                probability_delta, changed_features, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            assessment_id,
            created_at,
            _json_serialize(baseline_inputs),
            round(float(baseline_probability), 4),
            str(baseline_prediction),
            _json_serialize(modified_inputs) if modified_inputs is not None else None,
            round(float(modified_probability), 4) if modified_probability is not None else None,
            str(modified_prediction) if modified_prediction is not None else None,
            delta,
            _json_serialize(changed_features) if changed_features is not None else None,
            notes
        ))
        conn.commit()

    return assessment_id


def get_assessment(assessment_id: str, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieves a single assessment record by its ID."""
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM assessment_history WHERE assessment_id = ?", (assessment_id,))
        row = cursor.fetchone()
        if not row:
            return None

        record = dict(row)
        record["baseline_inputs"] = json.loads(record["baseline_inputs"])
        if record["modified_inputs"]:
            record["modified_inputs"] = json.loads(record["modified_inputs"])
        if record["changed_features"]:
            record["changed_features"] = json.loads(record["changed_features"])
        return record


def list_assessments(limit: int = 50, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """Lists the most recent assessment records up to limit."""
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT assessment_id, created_at, baseline_probability, baseline_prediction,
                   modified_probability, modified_prediction, probability_delta, notes
            FROM assessment_history
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        return [dict(r) for r in rows]


def get_assessment_count(db_path: str = DEFAULT_DB_PATH) -> int:
    """Returns the total number of stored assessments."""
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM assessment_history")
        return cursor.fetchone()[0]


def delete_assessment(assessment_id: str, db_path: str = DEFAULT_DB_PATH) -> bool:
    """Deletes an assessment record by ID. Returns True if deleted."""
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM assessment_history WHERE assessment_id = ?", (assessment_id,))
        conn.commit()
        return cursor.rowcount > 0
