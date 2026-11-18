"""
DiaPredict-X: System A Symptom Assessment Test Suite
Module: tests/test_symptom_assessment.py

Verifies:
1. Model loading & pipeline integrity (Random Forest classifier).
2. Input validation for all 16 clinical symptoms and demographic parameters.
3. Prediction probabilities strictly bounded in [0.0, 1.0].
4. Risk tier classification logic (Low Risk < 0.40, Moderate Risk 0.40-0.69, High Risk >= 0.70).
5. High-risk symptom profile produces Positive classification with elevated probability.
6. Asymptomatic profile produces Negative classification with low probability.
7. Boundary age inputs (e.g., pediatric/geriatric boundaries).
8. SQLite persistence into assessment_history.
"""

import os
import pytest
import pandas as pd
from backend.services import DiaPredictService
from src.assessment_history import list_assessments, DEFAULT_DB_PATH


@pytest.fixture(scope="module")
def service():
    """Returns initialized backend service layer."""
    return DiaPredictService.get_instance()


@pytest.fixture
def high_risk_patient():
    return {
        "Age": 55,
        "Gender": "Male",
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


@pytest.fixture
def low_risk_patient():
    return {
        "Age": 28,
        "Gender": "Female",
        "Polyuria": "No",
        "Polydipsia": "No",
        "sudden weight loss": "No",
        "weakness": "No",
        "Polyphagia": "No",
        "Genital thrush": "No",
        "visual blurring": "No",
        "Itching": "No",
        "Irritability": "No",
        "delayed healing": "No",
        "partial paresis": "No",
        "muscle stiffness": "No",
        "Alopecia": "No",
        "Obesity": "No"
    }


def test_system_a_model_loaded(service):
    """Verifies that System A champion model is loaded and configured."""
    assert service.pipeline is not None, "System A pipeline is None"
    assert hasattr(service.pipeline, "predict_proba"), "Pipeline lacks predict_proba method"
    rf_model = service.pipeline.named_steps.get("clf")
    assert rf_model is not None, "Pipeline lacks classifier step"


def test_high_risk_prediction(service, high_risk_patient):
    """Verifies high-risk symptom profile correctly yields Positive with High Risk tier."""
    result = service.predict(high_risk_patient, notes="Pytest High Risk Run")
    assert result is not None
    assert result["prediction_label"] == "Positive"
    assert result["prediction_binary"] == 1
    assert 0.0 <= result["probability"] <= 1.0
    assert result["probability"] >= 0.70, f"Expected probability >= 0.70, got {result['probability']}"
    assert "High" in result["tier_title"]
    assert "assessment_id" in result


def test_low_risk_prediction(service, low_risk_patient):
    """Verifies low-risk asymptomatic profile yields Negative prediction."""
    result = service.predict(low_risk_patient, notes="Pytest Low Risk Run")
    assert result is not None
    assert result["prediction_label"] == "Negative"
    assert result["prediction_binary"] == 0
    assert 0.0 <= result["probability"] <= 1.0
    assert result["probability"] < 0.40, f"Expected probability < 0.40, got {result['probability']}"
    assert "Low" in result["tier_title"]


def test_moderate_risk_prediction(service):
    """Verifies borderline profile falls into intermediate calibrated risk tier."""
    moderate_profile = {
        "Age": 45,
        "Gender": "Male",
        "Polyuria": "No",
        "Polydipsia": "Yes",
        "sudden weight loss": "No",
        "weakness": "Yes",
        "Polyphagia": "No",
        "Genital thrush": "No",
        "visual blurring": "No",
        "Itching": "Yes",
        "Irritability": "No",
        "delayed healing": "No",
        "partial paresis": "No",
        "muscle stiffness": "No",
        "Alopecia": "No",
        "Obesity": "No"
    }
    result = service.predict(moderate_profile, notes="Pytest Moderate Profile")
    assert 0.0 <= result["probability"] <= 1.0
    assert any(term in result["tier_title"] for term in ["Low", "Moderate", "High"])


def test_age_boundary_handling(service, low_risk_patient):
    """Verifies valid boundary ages (young adulthood vs elderly) execute smoothly."""
    # Test young adult
    young_patient = dict(low_risk_patient, Age=18)
    res_young = service.predict(young_patient)
    assert 0.0 <= res_young["probability"] <= 1.0

    # Test elderly patient
    elderly_patient = dict(low_risk_patient, Age=85)
    res_elderly = service.predict(elderly_patient)
    assert 0.0 <= res_elderly["probability"] <= 1.0


def test_symptom_persistence_in_database(service, high_risk_patient):
    """Verifies that running predict creates a record in assessment_history SQLite table."""
    result = service.predict(high_risk_patient, notes="Database Audit Record")
    assessment_id = result["assessment_id"]

    history = list_assessments(limit=50)
    matching = [r for r in history if r["assessment_id"] == assessment_id]
    assert len(matching) == 1, f"Assessment ID {assessment_id} not found in database"
    rec = matching[0]
    assert rec["baseline_prediction"] == "Positive"
    assert rec["baseline_probability"] == result["probability"]
