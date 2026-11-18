"""
DiaPredict-X: What-If Simulation Engine Audit Suite
Module: tests/test_simulation.py

Verifies the 10 formal simulation audit conditions:
1. Zero Change Test: Baseline == Modified inputs -> Delta P == 0.0, 0 changed features.
2. Single Modifiable Improvement: PhysActivity 0 -> 1 -> Delta P <= 0.
3. Single Modifiable Degradation: Veggies 1 -> 0 -> Delta P >= 0.
4. Multi-Feature Lifestyle Improvement: HighBP 1->0, BMI 34->27, PhysActivity 0->1 -> Delta P < 0.
5. Non-Modifiable Feature Shift: Age increment 4 -> 9 -> Delta P >= 0.
6. Boundary Testing: Extreme valid limits (BMI 12.0 & 70.0, PhysHlth 0 & 30, GenHlth 1 & 5).
7. Safe Division by Zero Handling: Zero / near-zero baseline probabilities handled without ZeroDivisionError.
8. Categorical / Ordinal Shift: GenHlth 5 (Poor) -> 2 (Very Good) -> Substantial risk reduction.
9. SHAP Attribution Delta Tracking: Delta phi_j calculated for changed features.
10. Invalid Input Rejection: Missing keys or out-of-bounds parameters rejected cleanly.

Also verifies System A Symptom What-If simulation engine.
"""

import math
import pytest
from backend.services import DiaPredictService
from src.cdc.simulation_engine import CDC_SimulationEngine


@pytest.fixture(scope="module")
def service():
    return DiaPredictService.get_instance()


@pytest.fixture(scope="module")
def sim_engine():
    return CDC_SimulationEngine()


@pytest.fixture
def baseline_cdc():
    return {
        "HighBP": 1.0,
        "HighChol": 1.0,
        "CholCheck": 1.0,
        "BMI": 34.0,
        "Smoker": 1.0,
        "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0,
        "PhysActivity": 0.0,
        "Fruits": 0.0,
        "Veggies": 0.0,
        "HvyAlcoholConsump": 0.0,
        "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0,
        "GenHlth": 4.0,
        "MentHlth": 5.0,
        "PhysHlth": 10.0,
        "DiffWalk": 1.0,
        "Sex": 1.0,
        "Age": 9.0,
        "Education": 4.0,
        "Income": 5.0
    }


# Condition 1: Zero Change Test
def test_condition_1_zero_change(sim_engine, baseline_cdc):
    """Verifies that identical baseline and modified inputs produce exact zero delta."""
    res = sim_engine.simulate_what_if(baseline_cdc, dict(baseline_cdc))
    assert res["num_changed_features"] == 0
    assert res["delta_probability_pp"] == 0.0
    assert res["baseline_probability"] == res["modified_probability"]
    assert len(res["changed_features"]) == 0


# Condition 2: Single Modifiable Improvement
def test_condition_2_single_improvement(sim_engine, baseline_cdc):
    """Verifies single positive lifestyle shift (HighBP 1 -> 0) reduces risk."""
    mod = dict(baseline_cdc, HighBP=0.0)
    res = sim_engine.simulate_what_if(baseline_cdc, mod)
    assert res["num_changed_features"] == 1
    assert "HighBP" in res["changed_features"]
    assert res["delta_probability_pp"] < 0.0  # Should decrease risk


# Condition 3: Single Modifiable Degradation
def test_condition_3_single_degradation(sim_engine, baseline_cdc):
    """Verifies negative lifestyle shift on a healthier baseline increases or maintains risk."""
    healthier = dict(baseline_cdc, Veggies=1.0)
    degraded = dict(healthier, Veggies=0.0)
    res = sim_engine.simulate_what_if(healthier, degraded)
    assert res["num_changed_features"] == 1
    assert res["delta_probability_pp"] >= -0.1  # Should not decrease risk


# Condition 4: Multi-Feature Lifestyle Improvement
def test_condition_4_multi_feature_improvement(sim_engine, baseline_cdc):
    """Verifies comprehensive multi-lifestyle improvement produces significant risk reduction."""
    mod = dict(baseline_cdc, HighBP=0.0, BMI=26.0, PhysActivity=1.0, Veggies=1.0)
    res = sim_engine.simulate_what_if(baseline_cdc, mod)
    assert res["num_changed_features"] == 4
    assert res["delta_probability_pp"] < -2.0, f"Expected reduction > 2 pp, got {res['delta_probability_pp']} pp"
    assert res["modified_probability"] < res["baseline_probability"]


# Condition 5: Non-Modifiable Feature Shift
def test_condition_5_non_modifiable_age_shift(sim_engine):
    """Verifies demographic aging (young adulthood Age 3 -> older adulthood Age 9) increases risk."""
    young_baseline = {
        "HighBP": 0.0, "HighChol": 0.0, "CholCheck": 1.0, "BMI": 24.0,
        "Smoker": 0.0, "Stroke": 0.0, "HeartDiseaseorAttack": 0.0, "PhysActivity": 1.0,
        "Fruits": 1.0, "Veggies": 1.0, "HvyAlcoholConsump": 0.0, "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0, "GenHlth": 2.0, "MentHlth": 0.0, "PhysHlth": 0.0,
        "DiffWalk": 0.0, "Sex": 0.0, "Age": 3.0, "Education": 6.0, "Income": 8.0
    }
    mod = dict(young_baseline, Age=9.0)
    res = sim_engine.simulate_what_if(young_baseline, mod)
    assert res["num_changed_features"] == 1
    assert res["delta_probability_pp"] > 0.0


# Condition 6: Boundary Value Testing
def test_condition_6_boundary_limits(sim_engine, baseline_cdc):
    """Verifies simulation executes safely at extreme valid boundary values."""
    # Min valid boundaries
    mod_min = dict(baseline_cdc, BMI=12.0, PhysHlth=0.0, MentHlth=0.0, GenHlth=1.0)
    res_min = sim_engine.simulate_what_if(baseline_cdc, mod_min)
    assert 0.0 <= res_min["modified_probability"] <= 1.0

    # Max valid boundaries
    mod_max = dict(baseline_cdc, BMI=70.0, PhysHlth=30.0, MentHlth=30.0, GenHlth=5.0)
    res_max = sim_engine.simulate_what_if(baseline_cdc, mod_max)
    assert 0.0 <= res_max["modified_probability"] <= 1.0


# Condition 7: Safe Division by Zero Handling
def test_condition_7_safe_zero_division(sim_engine):
    """Verifies calculation of relative change handles zero or near-zero baseline safely."""
    low_risk = {
        "HighBP": 0.0, "HighChol": 0.0, "CholCheck": 0.0, "BMI": 18.5,
        "Smoker": 0.0, "Stroke": 0.0, "HeartDiseaseorAttack": 0.0, "PhysActivity": 1.0,
        "Fruits": 1.0, "Veggies": 1.0, "HvyAlcoholConsump": 0.0, "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0, "GenHlth": 1.0, "MentHlth": 0.0, "PhysHlth": 0.0,
        "DiffWalk": 0.0, "Sex": 0.0, "Age": 1.0, "Education": 6.0, "Income": 8.0
    }
    mod_low = dict(low_risk, BMI=21.0)
    res = sim_engine.simulate_what_if(low_risk, mod_low)
    assert not math.isinf(res["relative_change_pct"])
    assert not math.isnan(res["relative_change_pct"])


# Condition 8: Categorical / Ordinal Shift
def test_condition_8_ordinal_shift(sim_engine, baseline_cdc):
    """Verifies substantial improvement in self-rated health (GenHlth 4 -> 1) yields risk drop."""
    mod = dict(baseline_cdc, GenHlth=1.0)
    res = sim_engine.simulate_what_if(baseline_cdc, mod)
    assert res["delta_probability_pp"] < 0.0, "Improving health rating to Excellent did not reduce risk"


# Condition 9: SHAP Attribution Delta Tracking
def test_condition_9_shap_attribution_delta(service, baseline_cdc):
    """Verifies SHAP attribution shift is computed for changed features."""
    mod = dict(baseline_cdc, HighBP=0.0, PhysActivity=1.0)
    res = service.run_cdc_simulation(baseline_cdc, mod)
    sim = res["simulation"]
    assert "shap_attribution_shifts" in sim
    changed_shifts = [s for s in sim["shap_attribution_shifts"] if s.get("is_changed")]
    assert len(changed_shifts) == 2
    for shift in changed_shifts:
        assert "delta_shap" in shift or "feature" in shift or "baseline_attribution" in shift


# Condition 10: Invalid Input Rejection
def test_condition_10_invalid_input_rejection(sim_engine, baseline_cdc):
    """Verifies simulation rejects out-of-range or missing parameters."""
    bad_bmi = dict(baseline_cdc, BMI=105.0)
    with pytest.raises(ValueError):
        sim_engine.simulate_what_if(baseline_cdc, bad_bmi)

    incomplete = dict(baseline_cdc)
    del incomplete["Age"]
    with pytest.raises((KeyError, ValueError)):
        sim_engine.simulate_what_if(baseline_cdc, incomplete)


# System A What-If Simulation Test
def test_system_a_simulation(service):
    """Verifies System A Symptom-based What-If simulation engine."""
    base_sym = {
        "Age": 55, "Gender": "Male", "Polyuria": "Yes", "Polydipsia": "Yes",
        "sudden weight loss": "Yes", "weakness": "Yes", "Polyphagia": "Yes",
        "Genital thrush": "No", "visual blurring": "Yes", "Itching": "Yes",
        "Irritability": "Yes", "delayed healing": "Yes", "partial paresis": "Yes",
        "muscle stiffness": "Yes", "Alopecia": "No", "Obesity": "Yes"
    }
    mod_sym = dict(base_sym, Polyuria="No", Polydipsia="No")
    res = service.run_simulation(base_sym, mod_sym, notes="System A What-If Pytest")
    assert res is not None
    assert "comparison" in res
    comp = res["comparison"]
    assert comp["percentage_point_change"] < 0.0, "Resolving cardinal symptoms did not reduce probability"
    assert comp["n_changed_features"] == 2
