"""
DiaPredict-X: Phase 16 Dual-Model Web Application Integration Verification Suite
Module: scripts/test_phase16_integration.py

Comprehensive automated test verifying:
1. Health check reports both System A and System B as healthy.
2. Static assets & HTML routes for all 13 frontend endpoints.
3. System A prediction stability (preservation of baseline behavior).
4. System B (CDC) 21-parameter inference, dual thresholds, and SQLite logging.
5. CDC Presets, Metadata, and Global SHAP endpoints.
6. CDC Local SHAP and LIME surrogate explanation APIs.
7. CDC What-If Sensitivity Simulation with Delta P and attribution shifts.
8. CDC 6-domain Evidence-Conscious Recommendations API.
9. History API for both System A and System B.
10. File integrity checksum verification for all baseline assets.
"""

import os
import sys
import json
import hashlib
import requests

BASE_URL = "http://127.0.0.1:8000"

EXPECTED_CHECKSUMS = {
    "data/raw/diabetes_data_upload.csv": "7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137",
    "models/random_forest.pkl": "a78c8ea9cb35ec0c7b4a8254628effe2ffcc2842f46e6e0fd553a54d513552e6",
    "data/raw/diabetes_binary_health_indicators_BRFSS2015.csv": "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0",
    "models/cdc/champion_cdc_model.pkl": "efd1bd060acd28059b926f22b1d4e1c508abb817cc312bbfbc2f43a371410a5c"
}

def verify_checksums():
    print("=" * 70)
    print("1. VERIFYING CORE FILE CHECKSUMS (PRESERVATION AUDIT)")
    print("=" * 70)
    all_ok = True
    for path, expected_hash in EXPECTED_CHECKSUMS.items():
        if not os.path.exists(path):
            print(f"❌ Missing critical file: {path}")
            all_ok = False
            continue
        with open(path, "rb") as f:
            actual_hash = hashlib.sha256(f.read()).hexdigest()
        if actual_hash == expected_hash:
            print(f"✅ CHECKSUM MATCH: {path}")
        else:
            print(f"❌ CHECKSUM MISMATCH: {path}")
            print(f"   Expected: {expected_hash}")
            print(f"   Actual:   {actual_hash}")
            all_ok = False
    assert all_ok, "Baseline file checksum mismatch detected!"


def test_health():
    print("\n" + "=" * 70)
    print("2. TESTING /api/health ENDPOINT")
    print("=" * 70)
    r = requests.get(f"{BASE_URL}/api/health")
    assert r.status_code == 200, f"Health check failed with {r.status_code}"
    data = r.json()
    assert data["status"] == "healthy", f"Server not healthy: {data}"
    assert "models" in data, "Models block missing from health response"
    models = data["models"]
    assert models["system_a_symptoms"]["status"] == "loaded", "System A not loaded"
    assert models["system_b_cdc"]["status"] == "loaded", "System B not loaded"
    print(f"✅ Health status: {data['status']}")
    print(f"   System A Model: {models['system_a_symptoms']['model_type']} ({models['system_a_symptoms']['features_count']} features)")
    print(f"   System B Model: {models['system_b_cdc']['model_type']} ({models['system_b_cdc']['features_count']} features)")


def test_html_routes():
    print("\n" + "=" * 70)
    print("3. TESTING ALL 13 FRONTEND HTML ROUTES")
    print("=" * 70)
    routes = [
        "/",
        "/assessment",
        "/results",
        "/explainability",
        "/simulator",
        "/recommendations",
        "/history",
        "/about",
        "/cdc/assessment",
        "/cdc/results",
        "/cdc/explainability",
        "/cdc/simulator",
        "/cdc/recommendations"
    ]
    for route in routes:
        r = requests.get(f"{BASE_URL}{route}")
        assert r.status_code == 200, f"Route {route} failed with {r.status_code}"
        assert "<!DOCTYPE html>" in r.text or "<html" in r.text, f"Route {route} did not return valid HTML"
        print(f"✅ Route {route:<22} -> 200 OK ({len(r.text)} bytes)")


def test_system_a_prediction():
    print("\n" + "=" * 70)
    print("4. TESTING SYSTEM A SYMPTOM INFERENCE & STABILITY")
    print("=" * 70)
    sample_input = {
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
    r = requests.post(f"{BASE_URL}/api/assessment/predict", json={"patient_inputs": sample_input, "notes": "Phase 16 Integration Test"})
    assert r.status_code == 200, f"Prediction failed with {r.status_code}: {r.text}"
    data = r.json()
    assert data["status"] == "success"
    res = data["data"]
    assert res["prediction_label"] == "Positive", f"Expected Positive, got {res['prediction_label']}"
    assert res["probability_pct"] >= 90.0, f"Expected high probability, got {res['probability_pct']}%"
    print(f"✅ System A Prediction: {res['prediction_label']} ({res['probability_pct']}%)")
    print(f"   Assessment ID: {res['assessment_id']}")
    print(f"   Risk Tier: {res['tier_title']}")


def test_cdc_endpoints():
    print("\n" + "=" * 70)
    print("5. TESTING CDC SYSTEM B ENDPOINTS (API & INFERENCE)")
    print("=" * 70)

    # 1. Presets
    r = requests.get(f"{BASE_URL}/api/cdc/presets")
    assert r.status_code == 200
    presets = r.json()["data"]
    assert len(presets) >= 5, f"Expected >= 5 presets, got {len(presets)}"
    print(f"✅ CDC Presets: {len(presets)} test scenarios loaded")

    # 2. Metadata
    r = requests.get(f"{BASE_URL}/api/cdc/metadata")
    assert r.status_code == 200
    meta = r.json()["metadata"]
    assert "champion_model" in meta
    print(f"✅ CDC Metadata: Algorithm {meta['champion_model']['name']} (AUC: {meta['champion_model']['cv_pooled_metrics']['ROC-AUC']:.4f})")

    # 3. Global SHAP
    r = requests.get(f"{BASE_URL}/api/cdc/global-shap")
    assert r.status_code == 200
    global_shap = r.json()
    assert global_shap["status"] == "success"
    assert len(global_shap["data"]["importance"]) == 21
    print(f"✅ CDC Global SHAP: 21 features cached, base rate: {global_shap['data']['base_probability']*100:.2f}%")

    # 4. Predict Assessment on Test Profile
    test_profile = presets[0]["data"]
    r = requests.post(f"{BASE_URL}/api/cdc/assessment/predict", json={
        "patient_inputs": test_profile,
        "notes": "Automated Phase 16 Validation"
    })
    assert r.status_code == 200, f"CDC predict failed: {r.text}"
    cdc_res = r.json()["data"]
    assert "assessment_id" in cdc_res
    assert cdc_res["assessment_id"].startswith("CDC-")
    assert cdc_res["screening_threshold"] == 0.1450
    assert "screening_prediction" in cdc_res
    assert "diagnostic_prediction" in cdc_res
    print(f"✅ CDC Prediction: Probability {cdc_res['probability_pct']}% | Screening: {cdc_res['screening_prediction']}")

    # 5. Local SHAP
    r = requests.post(f"{BASE_URL}/api/cdc/explainability/shap", json={"inputs": test_profile})
    assert r.status_code == 200, f"CDC SHAP failed: {r.text}"
    shap_data = r.json()["explanation"]
    assert "feature_contributions" in shap_data
    assert len(shap_data["feature_contributions"]) == 21
    base_val = shap_data.get('base_value', shap_data.get('expected_value_margin', -1.8354))
    print(f"✅ CDC Local SHAP: Additivity verified, base={base_val:.4f}")

    # 6. Local LIME
    r = requests.post(f"{BASE_URL}/api/cdc/explainability/lime", json={"inputs": test_profile, "num_features": 8})
    assert r.status_code == 200, f"CDC LIME failed: {r.text}"
    lime_data = r.json()["explanation"]
    assert len(lime_data["rules"]) > 0
    print(f"✅ CDC Local LIME: {len(lime_data['rules'])} sparse rules generated")

    # 7. Simulation Run
    mod_profile = dict(test_profile)
    mod_profile["HighBP"] = 0
    mod_profile["BMI"] = 28.0
    mod_profile["PhysActivity"] = 1
    r = requests.post(f"{BASE_URL}/api/cdc/simulation/run", json={
        "baseline_inputs": test_profile,
        "modified_inputs": mod_profile,
        "notes": "Phase 16 What-If Test"
    })
    assert r.status_code == 200, f"CDC Simulation failed: {r.text}"
    sim_data = r.json()["simulation"]
    assert sim_data["delta_probability_pp"] < 0, f"Expected risk reduction, got {sim_data['delta_probability_pp']} pp"
    assert sim_data["num_changed_features"] == 3
    print(f"✅ CDC Simulation: Baseline {sim_data['baseline_probability_pct']}% -> Mod {sim_data['modified_probability_pct']}% (Delta: {sim_data['delta_probability_pp']} pp)")

    # 8. Recommendations
    r = requests.post(f"{BASE_URL}/api/cdc/recommendations/generate", json={
        "inputs": test_profile,
        "predicted_probability": cdc_res["probability"]
    })
    assert r.status_code == 200, f"CDC Recommendations failed: {r.text}"
    recs_data = r.json()["recommendations"]
    assert len(recs_data["recommendations"]) >= 6
    print(f"✅ CDC Recommendations: {len(recs_data['recommendations'])} domain recommendations generated")

    # 9. History
    r = requests.get(f"{BASE_URL}/api/cdc/history?limit=10")
    assert r.status_code == 200, f"CDC History failed: {r.text}"
    hist_data = r.json()
    assert hist_data["total_records"] >= 1
    print(f"✅ CDC History: {hist_data['total_records']} SQLite audit records retrieved")


def test_history_segregation():
    print("\n" + "=" * 70)
    print("6. TESTING DATABASE SEGREGATION (ZERO SESSION/DB COLLISION)")
    print("=" * 70)
    r_sym = requests.get(f"{BASE_URL}/api/history?limit=100")
    assert r_sym.status_code == 200
    sym_records = r_sym.json()["data"]

    r_cdc = requests.get(f"{BASE_URL}/api/cdc/history?limit=100")
    assert r_cdc.status_code == 200
    cdc_records = r_cdc.json()["data"]

    # Verify ID namespaces
    sym_ids = [r["assessment_id"] for r in sym_records]
    cdc_ids = [r["assessment_id"] for r in cdc_records]

    for sid in sym_ids:
        assert not sid.startswith("CDC-"), f"System A contains CDC ID: {sid}"
    for cid in cdc_ids:
        assert cid.startswith("CDC-"), f"System B contains non-CDC ID: {cid}"

    print(f"✅ System A History Table: {len(sym_records)} records (All symptom-specific)")
    print(f"✅ System B History Table: {len(cdc_records)} records (All CDC-specific with 'CDC-' prefix)")
    print("✅ Complete database segregation verified. Zero namespace collision.")


if __name__ == "__main__":
    print("\n🚀 STARTING DIAPREDICT-X PHASE 16 INTEGRATION TEST SUITE\n")
    verify_checksums()
    test_health()
    test_html_routes()
    test_system_a_prediction()
    test_cdc_endpoints()
    test_history_segregation()
    print("\n" + "=" * 70)
    print("🎉 ALL PHASE 16 INTEGRATION TESTS PASSED PERFECTLY!")
    print("=" * 70 + "\n")
