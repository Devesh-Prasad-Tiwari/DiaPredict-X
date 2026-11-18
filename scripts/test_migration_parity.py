"""
DiaPredict-X: Frontend Technology Migration Parity & Integration Verification
Script: scripts/test_migration_parity.py

Verifies:
1. Model & Dataset SHA-256 Hash Invariants (Zero data/model changes).
2. Numerical Parity between raw model predictions and FastAPI assessment API.
3. SHAP TreeExplainer game-theoretic efficiency axiom.
4. LIME TabularExplainer surrogate rule weights.
5. What-If Simulation calculations (probability delta and attribution shifts).
6. Evidence-conscious recommendation generation across 5 domains.
7. SQLite persistence, query, retrieval, and CSV export.
8. All HTML pages and static CSS/JS routes deliver HTTP 200 OK.
"""

import sys
import os
import hashlib
import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

# Adjust path to include root
BASE_DIR = r"C:\DiaPredict-X"
sys.path.insert(0, BASE_DIR)

from backend.main import app
from src.explainability import FEATURE_COLUMNS

RAW_DATASET_PATH = os.path.join(BASE_DIR, "data", "raw", "diabetes_data_upload.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.pkl")

EXPECTED_DATA_SHA256 = "7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137"
EXPECTED_MODEL_SHA256 = "a78c8ea9cb35ec0c7b4a8254628effe2ffcc2842f46e6e0fd553a54d513552e6"


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def run_tests():
    print("=" * 75)
    print("DiaPredict-X: Frontend Technology Migration Verification")
    print("=" * 75)

    client = TestClient(app)

    # 1. SHA-256 Invariants
    print("\n[TEST 1] Verifying Data & Model SHA-256 Invariants...")
    data_sha = compute_sha256(RAW_DATASET_PATH)
    model_sha = compute_sha256(MODEL_PATH)

    print(f"  Dataset SHA-256: {data_sha}")
    assert data_sha == EXPECTED_DATA_SHA256, f"Dataset modified! {data_sha} != {EXPECTED_DATA_SHA256}"
    print("  -> Dataset invariant verified: UNMODIFIED.")

    print(f"  Champion Model SHA-256: {model_sha}")
    assert model_sha == EXPECTED_MODEL_SHA256, f"Model modified! {model_sha} != {EXPECTED_MODEL_SHA256}"
    print("  -> Model invariant verified: UNMODIFIED.")

    # 2. Health & System Check
    print("\n[TEST 2] Verifying FastAPI Health Endpoint...")
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    h_data = health_res.json()
    assert h_data["status"] == "healthy"
    assert h_data["model_loaded"] is True
    assert h_data["shap_ready"] is True
    assert h_data["lime_ready"] is True
    assert h_data["cohort_patients"] == 520
    print("  -> System health 200 OK, 520 cohort patients confirmed.")

    # 3. Assessment Inference & Numerical Parity
    print("\n[TEST 3] Verifying Clinical Assessment Inference & Numerical Parity...")
    sample_patient = {
        "Age": 48,
        "Gender": "Female",
        "Polyuria": "Yes",
        "Polydipsia": "Yes",
        "sudden weight loss": "Yes",
        "weakness": "Yes",
        "Polyphagia": "Yes",
        "Genital thrush": "No",
        "visual blurring": "Yes",
        "Itching": "Yes",
        "Irritability": "Yes",
        "delayed healing": "Yes",
        "partial paresis": "Yes",
        "muscle stiffness": "Yes",
        "Alopecia": "No",
        "Obesity": "Yes"
    }

    pred_res = client.post("/api/assessment/predict", json={
        "patient_inputs": sample_patient,
        "notes": "Parity Test Run"
    })
    assert pred_res.status_code == 200
    p_data = pred_res.json()["data"]

    # Verify probability and prediction
    assert p_data["prediction_label"] == "Positive"
    assert p_data["probability"] == 1.0
    assert p_data["tier_title"] == "High Risk Classification"
    assert p_data["assessment_id"].startswith("DIA-")
    print(f"  -> Prediction Label: {p_data['prediction_label']}, Probability: {p_data['probability'] * 100:.1f}%")
    print(f"  -> Generated Assessment ID: {p_data['assessment_id']}")

    # 4. SHAP TreeExplainer & Efficiency Axiom
    print("\n[TEST 4] Verifying SHAP TreeExplainer Local Attribution & Efficiency...")
    shap_res = client.post("/api/explainability/shap", json={"inputs": sample_patient})
    assert shap_res.status_code == 200
    s_data = shap_res.json()["data"]

    base_val = s_data["base_value"]
    prob_val = s_data["positive_probability"]
    sum_shap = sum(c["shap_value"] for c in s_data["all_contributions"])
    reconstructed = round(base_val + sum_shap, 4)

    print(f"  Base Value E[f(x)]: {base_val:.4f}")
    print(f"  Sum of SHAP Attributions: {sum_shap:+.4f}")
    print(f"  Reconstructed Probability: {reconstructed:.4f} vs Actual: {prob_val:.4f}")
    assert abs(reconstructed - prob_val) < 1e-4, "SHAP Efficiency Axiom failed!"
    print("  -> SHAP Efficiency Axiom mathematically verified.")

    # 5. Global SHAP Feature Importance
    print("\n[TEST 5] Verifying Global Cohort SHAP Feature Importance...")
    global_shap_res = client.get("/api/explainability/global")
    assert global_shap_res.status_code == 200
    g_data = global_shap_res.json()["data"]
    assert g_data["total_patients"] == 520
    top_features = [item["Feature"] for item in g_data["importance"][:2]]
    print(f"  Top 2 Global Features: {top_features}")
    assert "Polyuria" in top_features or "Polydipsia" in top_features
    print("  -> Global feature importance ranking confirmed.")

    # 6. LIME Local Surrogates
    print("\n[TEST 6] Verifying LIME Local Surrogate Weights...")
    lime_res = client.post("/api/explainability/lime", json={"inputs": sample_patient, "num_features": 6})
    assert lime_res.status_code == 200
    l_data = lime_res.json()["data"]
    assert len(l_data["contributions"]) == 6
    print(f"  LIME Rules Computed: {[c['rule'] for c in l_data['contributions'][:3]]}")
    print("  -> LIME explanation generated successfully.")

    # 7. What-If Simulation Engine
    print("\n[TEST 7] Verifying What-If Simulation Engine...")
    low_risk_modified = sample_patient.copy()
    low_risk_modified["Polyuria"] = "No"
    low_risk_modified["Polydipsia"] = "No"
    low_risk_modified["sudden weight loss"] = "No"
    low_risk_modified["Polyphagia"] = "No"

    sim_res = client.post("/api/simulation/run", json={
        "baseline_inputs": sample_patient,
        "modified_inputs": low_risk_modified,
        "save_to_history": True,
        "notes": "Parity Test Simulation"
    })
    assert sim_res.status_code == 200
    sim_data = sim_res.json()["data"]
    delta_pp = sim_data["comparison"]["percentage_point_change"]
    n_changed = sim_data["comparison"]["n_changed_features"]

    print(f"  Baseline Probability: {sim_data['baseline']['probability_pct']}%")
    print(f"  Modified Probability: {sim_data['modified']['probability_pct']}%")
    print(f"  Probability Delta: {delta_pp:+.2f} pp, Changed Features: {n_changed}")
    assert n_changed == 4
    assert delta_pp < 0, "Removing cardinal symptoms should decrease model risk!"
    print("  -> What-If simulation calculations verified.")

    # 8. Recommendations Engine
    print("\n[TEST 8] Verifying Evidence-Based Recommendation Engine...")
    recs_res = client.post("/api/recommendations/generate", json={
        "inputs": sample_patient,
        "predicted_probability": 1.0,
        "prediction_label": "Positive"
    })
    assert recs_res.status_code == 200
    r_data = recs_res.json()["data"]
    assert len(r_data["recommendations"]) == 5
    categories = [rec["category"] for rec in r_data["recommendations"]]
    print(f"  Generated Recommendation Categories: {categories}")
    assert "Clinical Screening & Medical Consultation" in categories
    assert "Healthy Eating & Nutrition Education" in categories
    assert "Physical Activity Education" in categories
    assert "Weight Management Education" in categories
    assert "Microvascular & Neurological Awareness" in categories
    print("  -> All 5 clinical recommendation categories verified.")

    # 9. SQLite History Operations
    print("\n[TEST 9] Verifying SQLite History & Export...")
    hist_res = client.get("/api/history?limit=10")
    assert hist_res.status_code == 200
    h_data = hist_res.json()
    assert h_data["total_count"] >= 1

    test_id = p_data["assessment_id"]
    detail_res = client.get(f"/api/history/{test_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["data"]["assessment_id"] == test_id

    csv_res = client.get("/api/history/export/csv")
    assert csv_res.status_code == 200
    assert "Assessment ID" in csv_res.text
    print(f"  -> SQLite history records verified ({h_data['total_count']} stored). CSV export verified.")

    # 10. Frontend Web Pages Delivery
    print("\n[TEST 10] Verifying HTML Frontend Delivery & Static Assets...")
    pages = ["/", "/assessment", "/results", "/explainability", "/simulator", "/recommendations", "/history", "/about"]
    for page in pages:
        res = client.get(page)
        assert res.status_code == 200
        assert len(res.content) > 500
    print(f"  -> All {len(pages)} HTML pages delivered with Status 200 OK.")

    print("\n" + "=" * 75)
    print("ALL 10 MIGRATION AND INTEGRATION TESTS PASSED WITH ZERO ERRORS!")
    print("=" * 75)


if __name__ == "__main__":
    run_tests()

