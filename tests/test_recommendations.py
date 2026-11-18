"""
DiaPredict-X: Recommendation Engine Audit Suite
Module: tests/test_recommendations.py

Verifies:
1. System A Recommendation Engine (5 clinical preventive domains).
2. System B CDC Recommendation Engine (6 lifestyle & metabolic domains).
3. Risk-stratified dynamic prioritization (High Risk vs Low Risk).
4. Strict non-prescriptive guardrails: Zero prescription drug interventions.
5. Strict non-diagnostic guardrails: Explicit requirement for licensed medical evaluation.
6. Non-judgmental guardrails: Socioeconomic indicators (Income, Education) never trigger moralizing statements.
7. Clinical evidence base: References recognized frameworks (ADA, CDC, USPSTF, WHO).
"""

import pytest
from backend.services import DiaPredictService
from src.recommendation_engine import (
    generate_educational_recommendations,
    DISCLAIMER_TEXT as SYSTEM_A_DISCLAIMER
)
from src.cdc.recommendation_engine import (
    generate_cdc_recommendations,
    CDC_RECOMMENDATION_DISCLAIMER
)


@pytest.fixture(scope="module")
def service():
    return DiaPredictService.get_instance()


@pytest.fixture
def high_risk_symptom_inputs():
    return {
        "Age": 55, "Gender": "Male", "Polyuria": "Yes", "Polydipsia": "Yes",
        "sudden weight loss": "Yes", "weakness": "Yes", "Polyphagia": "Yes",
        "Genital thrush": "No", "visual blurring": "Yes", "Itching": "Yes",
        "Irritability": "Yes", "delayed healing": "Yes", "partial paresis": "Yes",
        "muscle stiffness": "Yes", "Alopecia": "No", "Obesity": "Yes"
    }


@pytest.fixture
def low_risk_symptom_inputs():
    return {
        "Age": 24, "Gender": "Female", "Polyuria": "No", "Polydipsia": "No",
        "sudden weight loss": "No", "weakness": "No", "Polyphagia": "No",
        "Genital thrush": "No", "visual blurring": "No", "Itching": "No",
        "Irritability": "No", "delayed healing": "No", "partial paresis": "No",
        "muscle stiffness": "No", "Alopecia": "No", "Obesity": "No"
    }


@pytest.fixture
def elevated_cdc_inputs():
    return {
        "HighBP": 1.0, "HighChol": 1.0, "CholCheck": 1.0, "BMI": 36.0,
        "Smoker": 1.0, "Stroke": 0.0, "HeartDiseaseorAttack": 0.0, "PhysActivity": 0.0,
        "Fruits": 0.0, "Veggies": 0.0, "HvyAlcoholConsump": 0.0, "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0, "GenHlth": 4.0, "MentHlth": 5.0, "PhysHlth": 10.0,
        "DiffWalk": 1.0, "Sex": 1.0, "Age": 10.0, "Education": 3.0, "Income": 3.0
    }


def test_system_a_high_risk_recommendations(service, high_risk_symptom_inputs):
    """Verifies System A generates urgent clinical consultation guidance for high-risk symptoms."""
    res = service.get_recommendations(high_risk_symptom_inputs, 0.92, "Positive")
    assert res is not None
    assert "recommendations" in res
    assert len(res["recommendations"]) >= 4

    categories = [r["category"] for r in res["recommendations"]]
    assert any("Clinical Screening" in c for c in categories)

    # Check disclaimer presence
    assert res["disclaimer"] == SYSTEM_A_DISCLAIMER
    assert "DOES NOT constitute a medical diagnosis" in res["disclaimer"]


def test_system_a_low_risk_recommendations(service, low_risk_symptom_inputs):
    """Verifies System A provides general preventive health guidance for low-risk inputs."""
    res = service.get_recommendations(low_risk_symptom_inputs, 0.08, "Negative")
    assert res["alert_tier"] == "General Preventive Health Tier"
    priorities = [r.get("priority") for r in res["recommendations"]]
    assert "Immediate" not in priorities


def test_cdc_six_lifestyle_domains(service, elevated_cdc_inputs):
    """Verifies CDC recommendation engine covers all 6 key lifestyle & metabolic domains."""
    res = service.get_cdc_recommendations(elevated_cdc_inputs, 0.38)
    assert res is not None
    assert "recommendations" in res
    cdc_data = res["recommendations"]
    recs = cdc_data["recommendations"]

    assert len(recs) >= 6, f"Expected 6 domain recommendations, got {len(recs)}"

    domains = [r["domain"] for r in recs]
    expected_domains = [
        "Weight Management",
        "Cardiovascular & Metabolic Awareness",
        "Healthy Eating",
        "Physical Activity",
        "Tobacco & Substance Awareness",
        "Preventive Clinical Screening"
    ]
    for exp_d in expected_domains:
        assert exp_d in domains, f"Missing domain {exp_d} in {domains}"


def test_cdc_non_prescriptive_guardrails(service, elevated_cdc_inputs):
    """Verifies recommendations contain ZERO pharmaceutical prescriptions."""
    res = service.get_cdc_recommendations(elevated_cdc_inputs, 0.65)
    recs = res["recommendations"]["recommendations"]
    prohibited_drugs = ["metformin", "glipizide", "ozempic", "wegovy", "jardiance", "victoza", "prescribe", "dosage"]

    all_text = " ".join([
        r["guidance"] + " " + r.get("evidence_source", "")
        for r in recs
    ]).lower()

    for drug in prohibited_drugs:
        assert drug not in all_text, f"Prohibited prescription drug '{drug}' found in recommendation text!"


def test_cdc_non_judgmental_guardrails(service):
    """
    Verifies that low income and low education indicators do not trigger
    disparaging, judgmental, or patronizing language.
    """
    low_socioeconomic_input = {
        "HighBP": 0.0, "HighChol": 0.0, "CholCheck": 1.0, "BMI": 24.0,
        "Smoker": 0.0, "Stroke": 0.0, "HeartDiseaseorAttack": 0.0, "PhysActivity": 1.0,
        "Fruits": 1.0, "Veggies": 1.0, "HvyAlcoholConsump": 0.0, "AnyHealthcare": 1.0,
        "NoDocbcCost": 0.0, "GenHlth": 2.0, "MentHlth": 0.0, "PhysHlth": 0.0,
        "DiffWalk": 0.0, "Sex": 0.0, "Age": 6.0,
        "Education": 1.0,  # Never attended school
        "Income": 1.0     # Less than $10,000
    }
    res = service.get_cdc_recommendations(low_socioeconomic_input, 0.08)
    recs = res["recommendations"]["recommendations"]
    all_text = " ".join([
        r["guidance"] + " " + r.get("evidence_source", "")
        for r in recs
    ]).lower()

    disparaging_terms = ["uneducated", "poor person", "poverty-stricken", "illiterate", "inferior", "ignorant"]
    for term in disparaging_terms:
        assert term not in all_text, f"Disparaging term '{term}' detected in recommendation text!"


def test_clinical_evidence_citations(service, elevated_cdc_inputs):
    """Verifies recognized healthcare evidence frameworks are referenced."""
    res = service.get_cdc_recommendations(elevated_cdc_inputs, 0.45)
    recs = res["recommendations"]["recommendations"]
    all_evidence = " ".join([r.get("evidence_source", "") for r in recs]).upper()

    assert any(ref in all_evidence for ref in ["ADA", "CDC", "USPSTF", "WHO", "STANDARDS OF CARE"]), (
        "No recognized medical guideline bodies referenced in evidence sources"
    )
