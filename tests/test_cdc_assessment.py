"""
DiaPredict-X: System B CDC Lifestyle Assessment Test Suite
Module: tests/test_cdc_assessment.py

Verifies:
1. CDC Champion model loading & pipeline integrity (XGBoost).
2. Input validation for all 21 BRFSS health indicator parameters.
3. Prediction probabilities strictly bounded in [0.0, 1.0].
4. Dual cutoff evaluation:
   - Population screening cutoff: T* = 0.1450
   - Diagnostic cutoff: T = 0.5000
5. Boundary validation for continuous & ordinal indicators (BMI, GenHlth, MentHlth, PhysHlth, Age, Education, Income).
6. Missing / malformed input rejection.
7. Verification across standard CDC preset cohorts.
8. Persistence into cdc_assessment_history SQLite table with CDC- prefix.
"""

import pytest
import pandas as pd
from backend.services import DiaPredictService
from src.cdc.simulation_engine import CDC_SimulationEngine


@pytest.fixture(scope="module")
def service():
    return DiaPredictService.get_instance()


@pytest.fixture(scope="module")
def sim_engine():
    return CDC_SimulationEngine()


@pytest.fixture
def baseline_cdc_profile():
    return {
        "HighBP": 1.0,
        "HighChol": 1.0,
        "CholCheck": 1.0,
        "BMI": 33.0,
        "Smoker": 1.0,
        "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0,
        "PhysActivity": 0.0,
        "Fruits": 0.0,
        "Veggies": 1.0,
        "HvyAlcoholConsump": 0.0,
        "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0,
        "GenHlth": 4.0,
        "MentHlth": 5.0,
        "PhysHlth": 10.0,
        "DiffWalk": 1.0,
        "Sex": 1.0,
        "Age": 10.0,
        "Education": 4.0,
        "Income": 5.0
    }


@pytest.fixture
def healthy_cdc_profile():
    return {
        "HighBP": 0.0,
        "HighChol": 0.0,
        "CholCheck": 1.0,
        "BMI": 22.0,
        "Smoker": 0.0,
        "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0,
        "PhysActivity": 1.0,
        "Fruits": 1.0,
        "Veggies": 1.0,
        "HvyAlcoholConsump": 0.0,
        "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0,
        "GenHlth": 1.0,
        "MentHlth": 0.0,
        "PhysHlth": 0.0,
        "DiffWalk": 0.0,
        "Sex": 0.0,
        "Age": 3.0,
        "Education": 6.0,
        "Income": 8.0
    }


def test_cdc_model_loaded(service):
    """Verifies CDC champion model and preprocessing pipeline are loaded."""
    assert service.cdc_pipeline is not None, "CDC champion pipeline is None"
    assert hasattr(service.cdc_pipeline, "predict_proba"), "CDC model lacks predict_proba"
    xgb_clf = service.cdc_pipeline.named_steps.get("clf")
    assert xgb_clf is not None, "CDC pipeline lacks clf step"


def test_cdc_presets_loaded(service):
    """Verifies that pre-configured CDC evaluation cohorts are available and valid."""
    presets = service.get_cdc_presets()
    assert len(presets) >= 5, f"Expected at least 5 presets, found {len(presets)}"
    for p in presets:
        assert "id" in p
        assert "label" in p
        assert "data" in p
        assert len(p["data"]) == 21


def test_baseline_cdc_inference(service, baseline_cdc_profile):
    """Verifies CDC inference returns valid dual-cutoff stratification."""
    result = service.predict_cdc(baseline_cdc_profile, notes="CDC Pytest Baseline Inference")
    assert result is not None
    assert "probability" in result
    assert 0.0 <= result["probability"] <= 1.0
    assert result["probability_pct"] == round(result["probability"] * 100, 2)
    assert result["screening_threshold"] == 0.1450
    assert result["assessment_id"].startswith("CDC-")
    assert "screening_prediction" in result
    assert "diagnostic_prediction" in result


def test_healthy_profile_risk_level(service, healthy_cdc_profile):
    """Verifies healthy young profile produces low probability below screening threshold."""
    result = service.predict_cdc(healthy_cdc_profile, notes="CDC Healthy Profile")
    assert result["probability"] < 0.1450, f"Expected risk < 0.1450, got {result['probability']}"
    assert result["screening_prediction"] == "No Diabetes"
    assert result["diagnostic_prediction"] == "No Diabetes"


def test_dual_cutoff_divergence(sim_engine):
    """
    Verifies that for an intermediate risk probability (e.g. 0.16),
    screening_prediction is Prediabetes or Diabetes
    while diagnostic_prediction remains No Diabetes.
    """
    moderate_profile = {
        "HighBP": 1.0,
        "HighChol": 0.0,
        "CholCheck": 1.0,
        "BMI": 29.0,
        "Smoker": 0.0,
        "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0,
        "PhysActivity": 1.0,
        "Fruits": 1.0,
        "Veggies": 1.0,
        "HvyAlcoholConsump": 0.0,
        "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0,
        "GenHlth": 3.0,
        "MentHlth": 0.0,
        "PhysHlth": 2.0,
        "DiffWalk": 0.0,
        "Sex": 1.0,
        "Age": 8.0,
        "Education": 5.0,
        "Income": 6.0
    }
    res = sim_engine.assess_profile(moderate_profile)
    prob = res["probability"]
    assert 0.1450 <= prob < 0.5000
    assert res["screening_prediction"] == "Prediabetes or Diabetes"
    assert res["diagnostic_prediction"] == "No Diabetes"


def test_cdc_input_validation_boundary_limits(sim_engine, healthy_cdc_profile):
    """Verifies boundary limits on continuous and ordinal features."""
    # Invalid BMI (too low)
    bad_bmi_low = dict(healthy_cdc_profile, BMI=10.0)
    with pytest.raises(ValueError):
        sim_engine.validate_input(bad_bmi_low)

    # Invalid BMI (too high)
    bad_bmi_high = dict(healthy_cdc_profile, BMI=100.0)
    with pytest.raises(ValueError):
        sim_engine.validate_input(bad_bmi_high)

    # Invalid GenHlth (outside 1-5)
    bad_gen = dict(healthy_cdc_profile, GenHlth=6.0)
    with pytest.raises(ValueError):
        sim_engine.validate_input(bad_gen)

    # Invalid MentHlth (outside 0-30)
    bad_ment = dict(healthy_cdc_profile, MentHlth=35.0)
    with pytest.raises(ValueError):
        sim_engine.validate_input(bad_ment)

    # Invalid Age (outside 1-13)
    bad_age = dict(healthy_cdc_profile, Age=14.0)
    with pytest.raises(ValueError):
        sim_engine.validate_input(bad_age)


def test_cdc_missing_features_rejection(sim_engine, healthy_cdc_profile):
    """Verifies that omitting any required BRFSS feature raises error."""
    incomplete = dict(healthy_cdc_profile)
    del incomplete["HighBP"]
    with pytest.raises((KeyError, ValueError)):
        sim_engine.validate_input(incomplete)


def test_cdc_persistence_in_database(service, sim_engine, baseline_cdc_profile):
    """Verifies assessment persistence into cdc_assessment_history table."""
    res = service.predict_cdc(baseline_cdc_profile, notes="CDC Persistence Audit Test")
    assessment_id = res["assessment_id"]
    assert assessment_id.startswith("CDC-")

    history = sim_engine.get_assessment_history(limit=50)
    matching = [r for r in history if r["assessment_id"] == assessment_id]
    assert len(matching) == 1, f"Assessment ID {assessment_id} not persisted in CDC history table"
    assert matching[0]["assessment_id"].startswith("CDC-")
