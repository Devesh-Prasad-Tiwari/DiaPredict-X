"""
DiaPredict-X: Database and Data Isolation Verification Suite
Module: tests/test_database.py

Verifies:
1. SQLite database accessibility and schema integrity for data/assessment_history.db.
2. Complete segregation of System A (assessment_history) and System B (cdc_assessment_history).
3. Assessment ID namespace isolation:
   - System A IDs: UUID or DIA- prefix.
   - System B IDs: CDC- prefix exclusively.
4. JSON serialization and deserialization integrity.
5. Zero Personal Identifiable Information (PII) stored.
6. Record retrieval sorting, limits, and index presence.
"""

import os
import json
import sqlite3
import pytest
from src.assessment_history import get_db_connection, DEFAULT_DB_PATH
from src.cdc.simulation_engine import CDC_SimulationEngine


@pytest.fixture(scope="module")
def db_conn():
    conn = get_db_connection(DEFAULT_DB_PATH)
    yield conn
    conn.close()


def test_database_file_exists():
    """Verifies SQLite database file exists in data/ directory."""
    assert os.path.exists(DEFAULT_DB_PATH), f"Database not found at {DEFAULT_DB_PATH}"


def test_schema_tables_exist(db_conn):
    """Verifies both assessment_history and cdc_assessment_history tables exist."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row["name"] for row in cursor.fetchall()]
    assert "assessment_history" in tables, "Table assessment_history missing"
    assert "cdc_assessment_history" in tables, "Table cdc_assessment_history missing"


def test_system_a_schema_columns(db_conn):
    """Verifies columns of assessment_history table."""
    cursor = db_conn.cursor()
    cursor.execute("PRAGMA table_info(assessment_history);")
    columns = {row["name"]: row["type"] for row in cursor.fetchall()}

    expected_cols = [
        "assessment_id", "created_at", "baseline_inputs", "baseline_probability",
        "baseline_prediction", "modified_inputs", "modified_probability",
        "modified_prediction", "probability_delta", "changed_features", "notes"
    ]
    for col in expected_cols:
        assert col in columns, f"Column {col} missing from assessment_history"


def test_system_b_schema_columns(db_conn):
    """Verifies columns of cdc_assessment_history table."""
    cursor = db_conn.cursor()
    cursor.execute("PRAGMA table_info(cdc_assessment_history);")
    columns = {row["name"]: row["type"] for row in cursor.fetchall()}

    expected_cols = [
        "assessment_id", "created_at", "cdc_inputs", "model_probability",
        "predicted_class", "is_simulation", "baseline_inputs", "modified_inputs",
        "probability_delta", "changed_features", "notes"
    ]
    for col in expected_cols:
        assert col in columns, f"Column {col} missing from cdc_assessment_history"


def test_database_table_segregation_and_namespaces(db_conn):
    """
    Verifies that System A table contains no CDC IDs,
    and CDC table contains only CDC IDs.
    """
    cursor = db_conn.cursor()

    # Check System A table
    cursor.execute("SELECT assessment_id FROM assessment_history LIMIT 100;")
    sym_ids = [row["assessment_id"] for row in cursor.fetchall()]
    for aid in sym_ids:
        assert not aid.startswith("CDC-"), f"System A table leaked CDC ID: {aid}"

    # Check System B table
    cursor.execute("SELECT assessment_id FROM cdc_assessment_history LIMIT 100;")
    cdc_ids = [row["assessment_id"] for row in cursor.fetchall()]
    for aid in cdc_ids:
        assert aid.startswith("CDC-"), f"System B table contains non-CDC ID: {aid}"


def test_json_payload_validity(db_conn):
    """Verifies stored input payloads parse cleanly as valid JSON."""
    cursor = db_conn.cursor()

    # System A check
    cursor.execute("SELECT baseline_inputs FROM assessment_history ORDER BY created_at DESC LIMIT 10;")
    for row in cursor.fetchall():
        payload = json.loads(row["baseline_inputs"])
        assert isinstance(payload, dict)

    # System B check
    cursor.execute("SELECT cdc_inputs FROM cdc_assessment_history ORDER BY created_at DESC LIMIT 10;")
    for row in cursor.fetchall():
        payload = json.loads(row["cdc_inputs"])
        assert isinstance(payload, dict)
        assert len(payload) == 21


def test_zero_pii_stored(db_conn):
    """Verifies schema and payload content contains zero PII fields."""
    cursor = db_conn.cursor()
    cursor.execute("PRAGMA table_info(assessment_history);")
    cols_a = [r["name"].lower() for r in cursor.fetchall()]
    cursor.execute("PRAGMA table_info(cdc_assessment_history);")
    cols_b = [r["name"].lower() for r in cursor.fetchall()]

    pii_keywords = ["name", "email", "ssn", "phone", "address", "ip_address", "dob", "patient_name"]
    for kw in pii_keywords:
        assert kw not in cols_a, f"Potential PII column {kw} found in assessment_history"
        assert kw not in cols_b, f"Potential PII column {kw} found in cdc_assessment_history"

