"""
Comprehensive Live Verification Script for DiaPredict-X on Vercel
URL: https://diapredict-x.vercel.app
"""
import json
import urllib.request
import urllib.error
import sys

BASE_URL = "https://diapredict-x.vercel.app"

def test_endpoint(name, url, method="GET", payload=None):
    full_url = f"{BASE_URL}{url}"
    print(f"Testing [{method}] {name} -> {full_url} ...", end=" ", flush=True)
    headers = {"User-Agent": "DiaPredict-X-Verifier/1.0"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    
    req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            code = resp.getcode()
            content = resp.read().decode("utf-8", errors="replace")
            content_type = resp.headers.get("Content-Type", "")
            if code == 200:
                print(f"PASSED (HTTP {code}, {len(content)} bytes)")
                return True, content, content_type
            else:
                print(f"FAILED (HTTP {code})")
                return False, content, content_type
    except urllib.error.HTTPError as e:
        err_content = e.read().decode("utf-8", errors="replace")
        print(f"HTTP ERROR {e.code}: {err_content[:200]}")
        return False, err_content, ""
    except Exception as e:
        print(f"EXCEPTION: {str(e)}")
        return False, str(e), ""

def run_all_tests():
    results = {}
    
    # 1. Health check & Metadata
    success, resp, _ = test_endpoint("API Health", "/api/health")
    results["API Health"] = success
    if success:
        health_data = json.loads(resp)
        print("  Models Status:", health_data.get("models"))

    success, _, _ = test_endpoint("System A Metadata", "/api/metadata")
    results["System A Metadata"] = success

    success, _, _ = test_endpoint("System B CDC Metadata", "/api/cdc/metadata")
    results["System B Metadata"] = success

    # 2. Frontend HTML Pages
    pages = [
        ("Home Dashboard", "/"),
        ("Symptom Questionnaire", "/assessment"),
        ("CDC Questionnaire", "/cdc/assessment"),
        ("Symptom Results Page", "/results"),
        ("CDC Results Page", "/cdc/results"),
        ("Symptom Simulator", "/simulator"),
        ("CDC Simulator", "/cdc/simulator"),
        ("Symptom XAI", "/explainability"),
        ("CDC XAI", "/cdc/explainability"),
        ("Symptom Recommendations", "/recommendations"),
        ("CDC Recommendations", "/cdc/recommendations"),
        ("Assessment History Page", "/history"),
        ("About Page", "/about"),
    ]
    for name, path in pages:
        success, _, _ = test_endpoint(f"Page: {name}", path)
        results[name] = success

    # 3. Static Assets
    static_files = [
        ("Static CSS: style.css", "/static/css/style.css"),
        ("Static CSS: dashboard.css", "/static/css/dashboard.css"),
        ("Static JS: app.js", "/static/js/app.js"),
        ("Static JS: api.js", "/static/js/api.js"),
    ]
    for name, path in static_files:
        success, _, _ = test_endpoint(f"Static: {name}", path)
        results[name] = success

    # 4. System A Symptom Screening Model Prediction
    symptom_inputs = {
        "Age": 48,
        "Gender": "Male",
        "Polyuria": "Yes",
        "Polydipsia": "Yes",
        "sudden_weight_loss": "No",
        "weakness": "Yes",
        "Polyphagia": "Yes",
        "Genital_thrush": "No",
        "visual_blurring": "No",
        "Itching": "Yes",
        "Irritability": "No",
        "delayed_healing": "Yes",
        "partial_paresis": "No",
        "muscle_stiffness": "Yes",
        "Alopecia": "No",
        "Obesity": "Yes"
    }
    symptom_payload = {"patient_inputs": symptom_inputs, "notes": "Live Vercel Verification"}
    success, resp, _ = test_endpoint("System A Model Inference", "/api/assessment/predict", "POST", symptom_payload)
    results["System A Predict"] = success
    if success:
        pred_data = json.loads(resp)
        print(f"  System A Prediction: Risk Level = {pred_data.get('risk_level')}, Probability = {pred_data.get('probability')}")

    # 5. System B CDC Lifestyle Model Prediction
    cdc_inputs = {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 31.5,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 0,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 4,
        "MentHlth": 5,
        "PhysHlth": 10,
        "DiffWalk": 1,
        "Sex": 1,
        "Age": 9,
        "Education": 5,
        "Income": 6
    }
    cdc_payload = {"inputs": cdc_inputs, "notes": "Live Vercel Verification"}
    success, resp, _ = test_endpoint("System B CDC Model Inference", "/api/cdc/assessment/predict", "POST", cdc_payload)
    results["System B Predict"] = success
    if success:
        cdc_data = json.loads(resp)
        print(f"  System B CDC Prediction: Risk Level = {cdc_data.get('risk_level')}, Probability = {cdc_data.get('probability')}")

    # 6. What-If Simulators
    sim_a_inputs = {
        "Age": 48,
        "Gender": "Male",
        "Polyuria": "Yes",
        "Polydipsia": "Yes",
        "sudden weight loss": "No",
        "weakness": "Yes",
        "Polyphagia": "Yes",
        "Genital thrush": "No",
        "visual blurring": "No",
        "Itching": "Yes",
        "Irritability": "No",
        "delayed healing": "Yes",
        "partial paresis": "No",
        "muscle stiffness": "Yes",
        "Alopecia": "No",
        "Obesity": "Yes"
    }
    sim_a_payload = {
        "baseline_inputs": sim_a_inputs,
        "modified_inputs": {**sim_a_inputs, "Polyuria": "No", "Polydipsia": "No"},
        "save_to_history": False
    }
    success, resp, _ = test_endpoint("System A Simulation", "/api/simulation/run", "POST", sim_a_payload)
    results["System A Simulate"] = success

    sim_b_payload = {
        "baseline_inputs": cdc_inputs,
        "modified_inputs": {**cdc_inputs, "BMI": 24.0, "PhysActivity": 1, "HighBP": 0},
        "save_to_history": False
    }
    success, resp, _ = test_endpoint("System B CDC Simulation", "/api/cdc/simulation/run", "POST", sim_b_payload)
    results["System B Simulate"] = success

    # 7. Audit History
    success, resp, _ = test_endpoint("Audit History Query (System A)", "/api/history?limit=5")
    results["Audit History API (System A)"] = success

    success, resp, _ = test_endpoint("Audit History Query (System B)", "/api/cdc/history?limit=5")
    results["Audit History API (System B)"] = success

    # Summary
    print("\n" + "="*50)
    print("VERIFICATION SUMMARY")
    print("="*50)
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for k, v in results.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nTotal: {passed}/{total} Passed ({(passed/total)*100:.1f}%)")
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
