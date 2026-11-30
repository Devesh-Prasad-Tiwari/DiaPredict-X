"""
DiaPredict-X: Verification Suite for CDC Assessment Fix
Script: scripts/test_cdc_assessment_verification.py
Tests:
- Test A: Valid CDC assessment payload submission via backend API
- Test B: Binary input validation (strict 0 or 1)
- Test C: Discrete / Ordinal category boundary validation (GenHlth 1-5, Age 1-13, Education 1-6, Income 1-8)
- Test D: Continuous feature boundary validation (BMI 12-98, PhysHlth 0-30, MentHlth 0-30)
- Test E: Error formatting & [object Object] prevention verification
- Test F: SQLite persistence segregation in cdc_assessment_history
- Verification of SHA-256 hashes for raw datasets and trained models
"""

import os
import json
import sqlite3
import hashlib
import urllib.request
import urllib.error

BASE_DIR = r"C:\DiaPredict-X"
API_URL = "http://localhost:8000/api/cdc/assessment/predict"
DB_PATH = os.path.join(BASE_DIR, "data", "assessment_history.db")

EXPECTED_HASHES = {
    "data/raw/diabetes_data_upload.csv": "7889D9D0BEB7DD1CCC58DA99F72763F16AFB259B5DBBAA086F8195366FF66137",
    "models/random_forest.pkl": "A78C8EA9CB35EC0C7B4A8254628EFFE2FFCC2842F46E6E0FD553A54D513552E6",
    "data/raw/diabetes_binary_health_indicators_BRFSS2015.csv": "19F367E3E3350768F0C144C5D73EE5B355F67A57EAAA86CA7BD8AEC594D8B1D0",
    "models/cdc/champion_cdc_model.pkl": "EFD1BD060ACD28059B926F22B1D4E1C508ABB817CC312BBFBC2F43A371410A5C"
}

VALID_BASE_PROFILE = {
    "HighBP": 1,
    "HighChol": 1,
    "CholCheck": 1,
    "BMI": 34.0,
    "Smoker": 0,
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 1,
    "Fruits": 1,
    "Veggies": 1,
    "HvyAlcoholConsump": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "GenHlth": 2,
    "MentHlth": 0,
    "PhysHlth": 0,
    "DiffWalk": 0,
    "Sex": 0,
    "Age": 7,
    "Education": 5,
    "Income": 6
}


def send_request(payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed


def test_a_valid_submission():
    print("\n--- Test A: Valid CDC Assessment Submission ---")
    payload = {
        "patient_inputs": VALID_BASE_PROFILE,
        "notes": "Automated Test A Run"
    }
    status, res = send_request(payload)
    assert status == 200, f"Expected 200 OK, got {status}: {res}"
    data = res.get("data", {})
    assert "assessment_id" in data, "Missing assessment_id"
    assert "probability" in data, "Missing probability"
    assert "screening_prediction" in data, "Missing screening_prediction"
    assert "diagnostic_prediction" in data, "Missing diagnostic_prediction"
    assert "shap_explanation" in data, "Missing shap_explanation"
    assert "recommendations" in data, "Missing recommendations"
    print(f"PASS: Assessment ID {data['assessment_id']}, Prob: {data['probability_pct']}%, Screening: {data['screening_prediction']}")
    return data["assessment_id"]


def test_b_binary_validation():
    print("\n--- Test B: Binary Input Validation ---")
    binary_features = [
        "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
        "DiffWalk", "Smoker", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "Sex", "AnyHealthcare", "NoDocbcCost"
    ]
    for bf in binary_features:
        # Test invalid value 2
        bad_profile = dict(VALID_BASE_PROFILE)
        bad_profile[bf] = 2
        status, res = send_request({"patient_inputs": bad_profile})
        assert status == 422, f"Expected 422 for {bf}=2, got {status}: {res}"

        # Test invalid value -1
        bad_profile[bf] = -1
        status, res = send_request({"patient_inputs": bad_profile})
        assert status == 422, f"Expected 422 for {bf}=-1, got {status}: {res}"

    print(f"PASS: All {len(binary_features)} binary features strictly reject non-0/1 values.")


def test_c_ordinal_validation():
    print("\n--- Test C: Ordinal / Category Boundary Validation ---")
    checks = [
        ("GenHlth", 0, 422),
        ("GenHlth", 6, 422),
        ("Age", 0, 422),
        ("Age", 14, 422),
        ("Education", 0, 422),
        ("Education", 7, 422),
        ("Income", 0, 422),
        ("Income", 9, 422),
    ]
    for feat, val, expected_status in checks:
        bad_profile = dict(VALID_BASE_PROFILE)
        bad_profile[feat] = val
        status, res = send_request({"patient_inputs": bad_profile})
        assert status == expected_status, f"Expected {expected_status} for {feat}={val}, got {status}: {res}"

    print("PASS: GenHlth (1-5), Age (1-13), Education (1-6), Income (1-8) boundary checks verified.")


def test_d_continuous_boundaries():
    print("\n--- Test D: Continuous Feature Boundary Validation ---")
    checks = [
        ("BMI", 11.9, 422),
        ("BMI", 98.1, 422),
        ("PhysHlth", -1, 422),
        ("PhysHlth", 31, 422),
        ("MentHlth", -1, 422),
        ("MentHlth", 31, 422),
    ]
    for feat, val, expected_status in checks:
        bad_profile = dict(VALID_BASE_PROFILE)
        bad_profile[feat] = val
        status, res = send_request({"patient_inputs": bad_profile})
        assert status == expected_status, f"Expected {expected_status} for {feat}={val}, got {status}: {res}"

    # Also test valid boundary edges
    valid_edges = [
        ("BMI", 12.0),
        ("BMI", 98.0),
        ("PhysHlth", 0),
        ("PhysHlth", 30),
        ("MentHlth", 0),
        ("MentHlth", 30),
    ]
    for feat, val in valid_edges:
        edge_profile = dict(VALID_BASE_PROFILE)
        edge_profile[feat] = val
        status, res = send_request({"patient_inputs": edge_profile})
        assert status == 200, f"Expected 200 for valid boundary edge {feat}={val}, got {status}: {res}"

    print("PASS: BMI (12.0-98.0), PhysHlth (0-30), MentHlth (0-30) boundary limits strictly enforced.")


def test_e_error_structure():
    print("\n--- Test E: Error Response Structure & [object Object] Prevention ---")
    # Send null for BMI and PhysHlth
    bad_profile = dict(VALID_BASE_PROFILE)
    bad_profile["BMI"] = None
    bad_profile["PhysHlth"] = None
    status, res = send_request({"patient_inputs": bad_profile})
    assert status == 422, f"Expected 422, got {status}"
    assert "detail" in res, "Missing detail in 422 response"
    assert isinstance(res["detail"], list), "detail should be a list of errors"
    print(f"Pydantic 422 Detail sample: {res['detail'][:2]}")
    # Verify each detail has 'loc' and 'msg'
    for err in res["detail"]:
        assert "loc" in err and "msg" in err, f"Malformed error detail: {err}"
    print("PASS: Error structures match typed Pydantic contract.")


def test_f_sqlite_persistence(created_id):
    print("\n--- Test F: SQLite Database Segregation & Persistence ---")
    assert os.path.exists(DB_PATH), f"Database not found at {DB_PATH}"
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Verify both tables exist
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    assert "assessment_history" in tables, "Original symptom table (assessment_history) missing"
    assert "cdc_assessment_history" in tables, "CDC assessment history table missing"

    # Verify the test assessment is recorded in cdc_assessment_history
    cursor.execute("SELECT assessment_id, model_probability, predicted_class, cdc_inputs, is_simulation FROM cdc_assessment_history WHERE assessment_id = ?;", (created_id,))
    row = cursor.fetchone()
    assert row is not None, f"Assessment {created_id} not found in cdc_assessment_history"
    aid, prob, pclass, inputs_json, is_sim = row
    assert aid == created_id
    assert is_sim == 0
    parsed_inputs = json.loads(inputs_json)
    assert len(parsed_inputs) == 21, f"Expected 21 inputs, got {len(parsed_inputs)}"

    # Verify symptom assessment_history table was NOT written to by this CDC assessment
    cursor.execute("SELECT COUNT(*) FROM assessment_history WHERE assessment_id = ?;", (created_id,))
    symptom_match = cursor.fetchone()[0]
    assert symptom_match == 0, "CDC assessment erroneously inserted into symptom assessment_history table!"

    cursor.execute("SELECT COUNT(*) FROM cdc_assessment_history;")
    cdc_total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM assessment_history;")
    symptom_total = cursor.fetchone()[0]

    conn.close()
    print(f"PASS: Segregation verified. CDC table records: {cdc_total}, Symptom table records: {symptom_total}.")


def verify_hashes():
    print("\n--- Baseline Cryptographic Hash Verification ---")
    all_matched = True
    for rel_path, expected_hash in EXPECTED_HASHES.items():
        full_path = os.path.join(BASE_DIR, rel_path)
        assert os.path.exists(full_path), f"File not found: {full_path}"
        hasher = hashlib.sha256()
        with open(full_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        calc_hash = hasher.hexdigest().upper()
        if calc_hash == expected_hash.upper():
            print(f"OK  [{rel_path}] -> {calc_hash}")
        else:
            print(f"FAIL [{rel_path}] -> Expected {expected_hash}, got {calc_hash}")
            all_matched = False
    assert all_matched, "One or more cryptographic hashes did not match baseline!"
    print("PASS: All 4 models and raw datasets are bit-for-bit preserved.")


if __name__ == "__main__":
    aid = test_a_valid_submission()
    test_b_binary_validation()
    test_c_ordinal_validation()
    test_d_continuous_boundaries()
    test_e_error_structure()
    test_f_sqlite_persistence(aid)
    verify_hashes()
    print("\nALL BACKEND AND PERSISTENCE VERIFICATION TESTS PASSED SUCCESSFULLY!")
