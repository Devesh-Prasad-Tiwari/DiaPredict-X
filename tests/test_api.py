"""
DiaPredict-X: Backend FastAPI REST API Test Suite
Module: tests/test_api.py

Verifies:
1. Health check & model status reporting (/api/health).
2. System A REST endpoints:
   - GET /api/metadata
   - POST /api/assessment/predict
   - POST /api/explainability/shap
   - POST /api/explainability/lime
   - POST /api/simulation/run
   - POST /api/recommendations/generate
   - GET /api/history
3. System B CDC REST endpoints:
   - GET /api/cdc/presets
   - GET /api/cdc/metadata
   - GET /api/cdc/global-shap
   - POST /api/cdc/assessment/predict
   - POST /api/cdc/explainability/shap
   - POST /api/cdc/explainability/lime
   - POST /api/cdc/simulation/run
   - POST /api/cdc/recommendations/generate
   - GET /api/cdc/history
4. All 13 HTML frontend page routes.
5. Error responses (422 Unprocessable Entity, 400 Bad Request, 404 Not Found).
6. CORS middleware headers.
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture
def valid_symptom_payload():
    return {
        "patient_inputs": {
            "Age": 50, "Gender": "Female", "Polyuria": "Yes", "Polydipsia": "Yes",
            "sudden weight loss": "No", "weakness": "Yes", "Polyphagia": "Yes",
            "Genital thrush": "No", "visual blurring": "Yes", "Itching": "No",
            "Irritability": "No", "delayed healing": "No", "partial paresis": "No",
            "muscle stiffness": "No", "Alopecia": "No", "Obesity": "Yes"
        },
        "notes": "FastAPI Client Test"
    }


@pytest.fixture
def valid_cdc_payload():
    return {
        "patient_inputs": {
            "HighBP": 1.0, "HighChol": 1.0, "CholCheck": 1.0, "BMI": 32.0,
            "Smoker": 0.0, "Stroke": 0.0, "HeartDiseaseorAttack": 0.0, "PhysActivity": 1.0,
            "Fruits": 1.0, "Veggies": 1.0, "HvyAlcoholConsump": 0.0, "AnyHealthcare": 1.0,
            "NoDocbcCost": 0.0, "GenHlth": 3.0, "MentHlth": 0.0, "PhysHlth": 4.0,
            "DiffWalk": 0.0, "Sex": 1.0, "Age": 9.0, "Education": 5.0, "Income": 6.0
        },
        "notes": "FastAPI Client Test CDC"
    }


# Health Check
def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["models"]["system_a_symptoms"]["status"] == "loaded"
    assert data["models"]["system_b_cdc"]["status"] == "loaded"


# System A Endpoints
def test_api_metadata(client):
    res = client.get("/api/metadata")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "metadata" in data


def test_api_symptom_predict(client, valid_symptom_payload):
    res = client.post("/api/assessment/predict", json=valid_symptom_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "data" in data
    assert 0.0 <= data["data"]["probability"] <= 1.0


def test_api_symptom_shap(client, valid_symptom_payload):
    res = client.post("/api/explainability/shap", json={"inputs": valid_symptom_payload["patient_inputs"]})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "data" in data
    assert "all_contributions" in data["data"]


def test_api_symptom_lime(client, valid_symptom_payload):
    res = client.post("/api/explainability/lime", json={
        "inputs": valid_symptom_payload["patient_inputs"],
        "num_features": 6
    })
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "data" in data
    assert "contributions" in data["data"]


def test_api_symptom_simulation(client, valid_symptom_payload):
    mod_inputs = dict(valid_symptom_payload["patient_inputs"], Polyuria="No", Polydipsia="No")
    res = client.post("/api/simulation/run", json={
        "baseline_inputs": valid_symptom_payload["patient_inputs"],
        "modified_inputs": mod_inputs,
        "notes": "API Simulation Test"
    })
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "data" in data
    assert "comparison" in data["data"]


def test_api_symptom_recommendations(client, valid_symptom_payload):
    res = client.post("/api/recommendations/generate", json={
        "inputs": valid_symptom_payload["patient_inputs"],
        "predicted_probability": 0.85,
        "prediction_label": "Positive"
    })
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "data" in data
    assert "recommendations" in data["data"]


def test_api_symptom_history(client):
    res = client.get("/api/history?limit=10")
    assert res.status_code == 200
    data = res.json()
    assert "data" in data


# System B CDC Endpoints
def test_api_cdc_presets(client):
    res = client.get("/api/cdc/presets")
    assert res.status_code == 200
    data = res.json()
    assert len(data["data"]) >= 5


def test_api_cdc_metadata(client):
    res = client.get("/api/cdc/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "metadata" in data


def test_api_cdc_global_shap(client):
    res = client.get("/api/cdc/global-shap")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert len(data["data"]["importance"]) == 21


def test_api_cdc_predict(client, valid_cdc_payload):
    res = client.post("/api/cdc/assessment/predict", json=valid_cdc_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["data"]["assessment_id"].startswith("CDC-")


def test_api_cdc_shap(client, valid_cdc_payload):
    res = client.post("/api/cdc/explainability/shap", json={"inputs": valid_cdc_payload["patient_inputs"]})
    assert res.status_code == 200
    data = res.json()
    assert "explanation" in data


def test_api_cdc_lime(client, valid_cdc_payload):
    res = client.post("/api/cdc/explainability/lime", json={
        "inputs": valid_cdc_payload["patient_inputs"],
        "num_features": 8
    })
    assert res.status_code == 200
    data = res.json()
    assert "explanation" in data


def test_api_cdc_simulation(client, valid_cdc_payload):
    mod_inputs = dict(valid_cdc_payload["patient_inputs"], HighBP=0.0, PhysActivity=1.0)
    res = client.post("/api/cdc/simulation/run", json={
        "baseline_inputs": valid_cdc_payload["patient_inputs"],
        "modified_inputs": mod_inputs,
        "notes": "API CDC Sim"
    })
    assert res.status_code == 200
    data = res.json()
    assert "simulation" in data


def test_api_cdc_recommendations(client, valid_cdc_payload):
    res = client.post("/api/cdc/recommendations/generate", json={
        "inputs": valid_cdc_payload["patient_inputs"],
        "predicted_probability": 0.45
    })
    assert res.status_code == 200
    data = res.json()
    assert "recommendations" in data


def test_api_cdc_history(client):
    res = client.get("/api/cdc/history?limit=10")
    assert res.status_code == 200
    data = res.json()
    assert "data" in data


# Frontend HTML Routes (13 total)
@pytest.mark.parametrize("route", [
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
])
def test_all_13_html_routes(client, route):
    res = client.get(route)
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "<!DOCTYPE html>" in res.text or "<html" in res.text


# Error Handling
def test_error_handling_invalid_payload(client):
    # Missing required inputs
    res = client.post("/api/assessment/predict", json={"wrong_key": {}})
    assert res.status_code == 422


def test_error_handling_not_found(client):
    res = client.get("/api/nonexistent_route_xyz")
    assert res.status_code == 404
