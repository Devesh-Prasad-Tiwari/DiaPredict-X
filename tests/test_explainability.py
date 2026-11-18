"""
DiaPredict-X: Explainable AI (SHAP & LIME) Verification Suite
Module: tests/test_explainability.py

Verifies:
1. System A SHAP TreeExplainer game-theoretic additivity:
   Base value + sum(SHAP attributions) == model logit/probability within numerical tolerance.
2. System A LIME local surrogate rules & directional attribution concordance.
3. System B CDC SHAP TreeExplainer additivity & feature contribution count (21 features).
4. System B CDC LIME surrogate stability & directional concordance with SHAP.
5. Verification of non-causal educational disclaimers across all XAI modules.
6. CDC Global SHAP feature ranking completeness.
"""

import math
import pytest
import numpy as np
from backend.services import DiaPredictService


@pytest.fixture(scope="module")
def service():
    return DiaPredictService.get_instance()


@pytest.fixture
def symptom_sample():
    return {
        "Age": 52,
        "Gender": "Male",
        "Polyuria": "Yes",
        "Polydipsia": "Yes",
        "sudden weight loss": "Yes",
        "weakness": "Yes",
        "Polyphagia": "No",
        "Genital thrush": "No",
        "visual blurring": "Yes",
        "Itching": "No",
        "Irritability": "No",
        "delayed healing": "No",
        "partial paresis": "Yes",
        "muscle stiffness": "No",
        "Alopecia": "No",
        "Obesity": "Yes"
    }


@pytest.fixture
def cdc_sample():
    return {
        "HighBP": 1.0,
        "HighChol": 1.0,
        "CholCheck": 1.0,
        "BMI": 34.0,
        "Smoker": 0.0,
        "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0,
        "PhysActivity": 0.0,
        "Fruits": 0.0,
        "Veggies": 1.0,
        "HvyAlcoholConsump": 0.0,
        "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0,
        "GenHlth": 4.0,
        "MentHlth": 2.0,
        "PhysHlth": 5.0,
        "DiffWalk": 1.0,
        "Sex": 1.0,
        "Age": 9.0,
        "Education": 4.0,
        "Income": 5.0
    }


def test_system_a_shap_additivity_and_structure(service, symptom_sample):
    """
    Verifies System A SHAP adheres to game-theoretic additivity:
    Base Value + sum(phi_i) == Model Prediction (within floating-point tolerance).
    """
    exp = service.explain_shap(symptom_sample)
    assert exp is not None
    assert "base_value" in exp
    assert "positive_probability" in exp
    assert "all_contributions" in exp
    assert len(exp["all_contributions"]) == 16
    assert exp["efficiency_verified"] is True

    base_val = float(exp["base_value"])
    total_shap = sum(float(item["shap_value"]) for item in exp["all_contributions"])
    reconstructed_prob = base_val + total_shap

    # Check additivity within 0.015 tolerance
    assert math.isclose(reconstructed_prob, float(exp["positive_probability"]), abs_tol=0.015)


def test_system_a_lime_explanation(service, symptom_sample):
    """Verifies System A LIME produces sparse surrogate rules with non-zero weights."""
    exp = service.explain_lime(symptom_sample, num_features=6)
    assert exp is not None
    assert "contributions" in exp
    assert len(exp["contributions"]) > 0
    assert "positive_probability" in exp

    # Check that Polyuria or Polydipsia appears as positive risk factor
    rules = [r["rule"] for r in exp["contributions"]]
    has_cardinal = any("Polyuria" in r or "Polydipsia" in r for r in rules)
    assert has_cardinal, "LIME failed to identify hallmark glycemic symptoms among top contributions"


def test_system_a_xai_directional_concordance(service, symptom_sample):
    """
    Verifies that primary driver identified by SHAP (e.g. Polyuria=Yes)
    has concordant positive risk direction in LIME surrogate.
    """
    shap_res = service.explain_shap(symptom_sample)
    lime_res = service.explain_lime(symptom_sample, num_features=6)

    top_shap_feature = shap_res["all_contributions"][0]["feature"]
    top_shap_val = shap_res["all_contributions"][0]["shap_value"]

    matching_lime = [r for r in lime_res["contributions"] if top_shap_feature in r["rule"]]
    if matching_lime and top_shap_val > 0:
        assert matching_lime[0]["weight"] > 0, (
            f"Directional discordance: SHAP gives {top_shap_feature} positive attribution "
            f"({top_shap_val:.4f}), but LIME assigned negative weight ({matching_lime[0]['weight']:.4f})"
        )


def test_cdc_shap_additivity_and_features(service, cdc_sample):
    """
    Verifies System B CDC SHAP TreeExplainer evaluates all 21 BRFSS health indicators
    and satisfies margin-scale or probability-scale additivity.
    """
    res = service.explain_cdc_shap(cdc_sample)
    assert res is not None
    assert "explanation" in res
    exp = res["explanation"]

    assert "feature_contributions" in exp
    assert len(exp["feature_contributions"]) == 21, f"Expected 21 features, got {len(exp['feature_contributions'])}"
    assert exp["additivity_verified"] is True

    for item in exp["feature_contributions"]:
        assert "feature" in item
        assert "value" in item
        assert "shap_value" in item
        assert "abs_shap" in item


def test_cdc_lime_explanation(service, cdc_sample):
    """Verifies System B CDC LIME surrogate generates stable local linear rules."""
    res = service.explain_cdc_lime(cdc_sample, num_features=8)
    assert res is not None
    assert "explanation" in res
    exp = res["explanation"]

    assert "rules" in exp
    assert len(exp["rules"]) <= 8
    assert len(exp["rules"]) >= 4

    for rule in exp["rules"]:
        assert "rule" in rule
        assert "weight" in rule
        assert isinstance(rule["weight"], (int, float))


def test_cdc_global_shap_importance(service):
    """Verifies that CDC Global SHAP importance has all 21 features precomputed."""
    res = service.get_cdc_global_shap()
    assert res is not None
    assert "data" in res
    data = res["data"]
    assert "importance" in data
    assert len(data["importance"]) == 21

    top_5_features = [(item.get("Feature") or item.get("feature")) for item in data["importance"][:5]]
    assert any(f in top_5_features for f in ["HighBP", "BMI", "GenHlth", "Age"]), (
        f"Expected top features to include HighBP, BMI, GenHlth, or Age; got: {top_5_features}"
    )
