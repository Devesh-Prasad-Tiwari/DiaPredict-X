"""
DiaPredict-X: Directional Concordance Verification Script
Module: scripts/verify_directional_concordance.py

Investigates and calculates exact directional concordance between SHAP
and LIME explainability models across representative test profiles.

Formula:
Directional Concordance (%) = (Number of concordant evaluated cases / Total evaluated cases) * 100
"""

import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.services import DiaPredictService

def main():
    service = DiaPredictService.get_instance()
    print("=" * 75)
    print("🔬 DIAPREDICT-X: EXPLAINABILITY DIRECTIONAL CONCORDANCE AUDIT")
    print("=" * 75)

    # 1. System A Evaluation Profiles
    system_a_cases = [
        {
            "id": "A-CASE-1",
            "name": "High-Risk Polyuria/Polydipsia Profile",
            "inputs": {
                "Age": 55, "Gender": "Male", "Polyuria": "Yes", "Polydipsia": "Yes",
                "sudden weight loss": "Yes", "weakness": "Yes", "Polyphagia": "Yes",
                "Genital thrush": "No", "visual blurring": "Yes", "Itching": "Yes",
                "Irritability": "Yes", "delayed healing": "Yes", "partial paresis": "Yes",
                "muscle stiffness": "Yes", "Alopecia": "No", "Obesity": "Yes"
            }
        },
        {
            "id": "A-CASE-2",
            "name": "Asymptomatic Low-Risk Profile",
            "inputs": {
                "Age": 28, "Gender": "Female", "Polyuria": "No", "Polydipsia": "No",
                "sudden weight loss": "No", "weakness": "No", "Polyphagia": "No",
                "Genital thrush": "No", "visual blurring": "No", "Itching": "No",
                "Irritability": "No", "delayed healing": "No", "partial paresis": "No",
                "muscle stiffness": "No", "Alopecia": "No", "Obesity": "No"
            }
        },
        {
            "id": "A-CASE-3",
            "name": "Borderline Profile (Polydipsia only)",
            "inputs": {
                "Age": 45, "Gender": "Male", "Polyuria": "No", "Polydipsia": "Yes",
                "sudden weight loss": "No", "weakness": "Yes", "Polyphagia": "No",
                "Genital thrush": "No", "visual blurring": "No", "Itching": "Yes",
                "Irritability": "No", "delayed healing": "No", "partial paresis": "No",
                "muscle stiffness": "No", "Alopecia": "No", "Obesity": "No"
            }
        },
        {
            "id": "A-CASE-4",
            "name": "Polyuria Predominant Profile",
            "inputs": {
                "Age": 50, "Gender": "Female", "Polyuria": "Yes", "Polydipsia": "No",
                "sudden weight loss": "No", "weakness": "Yes", "Polyphagia": "Yes",
                "Genital thrush": "No", "visual blurring": "No", "Itching": "No",
                "Irritability": "No", "delayed healing": "No", "partial paresis": "No",
                "muscle stiffness": "No", "Alopecia": "No", "Obesity": "No"
            }
        },
        {
            "id": "A-CASE-5",
            "name": "Elderly Multimorbid Symptom Profile",
            "inputs": {
                "Age": 68, "Gender": "Male", "Polyuria": "Yes", "Polydipsia": "Yes",
                "sudden weight loss": "No", "weakness": "Yes", "Polyphagia": "No",
                "Genital thrush": "Yes", "visual blurring": "Yes", "Itching": "Yes",
                "Irritability": "No", "delayed healing": "Yes", "partial paresis": "No",
                "muscle stiffness": "No", "Alopecia": "Yes", "Obesity": "Yes"
            }
        }
    ]

    print("\n--- SECTION 1: SYSTEM A (SYMPTOM MODEL) CONCORDANCE ---")
    concordant_a = 0
    total_a = len(system_a_cases)

    for case in system_a_cases:
        shap_res = service.explain_shap(case["inputs"])
        lime_res = service.explain_lime(case["inputs"], num_features=6)

        top_shap = shap_res["all_contributions"][0]
        top_feat = top_shap["feature"]
        shap_sign = 1 if top_shap["shap_value"] > 0 else -1

        matching_lime = [r for r in lime_res["contributions"] if top_feat in r["rule"]]
        if matching_lime:
            lime_sign = 1 if matching_lime[0]["weight"] > 0 else -1
            is_concordant = (shap_sign == lime_sign)
        else:
            lime_sign = 0
            is_concordant = False

        if is_concordant:
            concordant_a += 1

        print(f"[{case['id']}] {case['name']}")
        print(f"  Top SHAP Feature: {top_feat} (Value={top_shap['shap_value']:.4f}, Sign={shap_sign})")
        if matching_lime:
            print(f"  Matching LIME:    {matching_lime[0]['rule']} (Weight={matching_lime[0]['weight']:.4f}, Sign={lime_sign})")
        else:
            print(f"  Matching LIME:    Not selected in top 6 surrogate rules")
        print(f"  Directional Concordance: {'CONCORDANT' if is_concordant else 'DISCORDANT'}\n")

    rate_a = (concordant_a / total_a) * 100.0
    print(f"System A Directional Concordance: {concordant_a}/{total_a} = {rate_a:.1f}%")

    # 2. System B Evaluation Profiles (5 CDC Presets)
    print("\n--- SECTION 2: SYSTEM B (CDC LIFESTYLE MODEL) CONCORDANCE ---")
    cdc_presets = service.get_cdc_presets()
    concordant_b = 0
    total_b = len(cdc_presets)

    for preset in cdc_presets:
        shap_res = service.explain_cdc_shap(preset["data"])["explanation"]
        lime_res = service.explain_cdc_lime(preset["data"], num_features=8)["explanation"]

        top_shap = shap_res["feature_contributions"][0]
        top_feat = top_shap["feature"]
        shap_sign = 1 if top_shap["shap_value"] > 0 else -1

        matching_lime = [r for r in lime_res["rules"] if top_feat in r["rule"]]
        if matching_lime:
            lime_sign = 1 if matching_lime[0]["weight"] > 0 else -1
            is_concordant = (shap_sign == lime_sign)
        else:
            lime_sign = 0
            is_concordant = False

        if is_concordant:
            concordant_b += 1

        print(f"[{preset['id']}] {preset['label']}")
        print(f"  Top SHAP Feature: {top_feat} (Attribution={top_shap['shap_value']:.4f}, Sign={shap_sign})")
        if matching_lime:
            print(f"  Matching LIME:    {matching_lime[0]['rule']} (Weight={matching_lime[0]['weight']:.4f}, Sign={lime_sign})")
        else:
            print(f"  Matching LIME:    Not in top 8 sparse rules")
        print(f"  Directional Concordance: {'CONCORDANT' if is_concordant else 'DISCORDANT'}\n")

    rate_b = (concordant_b / total_b) * 100.0
    print(f"System B Directional Concordance: {concordant_b}/{total_b} = {rate_b:.1f}%")

    print("\n" + "=" * 75)
    print(f"OVERALL EVALUATION SUMMARY:")
    print(f"  System A: {concordant_a}/{total_a} cases ({rate_a:.1f}%) on primary drivers.")
    print(f"  System B: {concordant_b}/{total_b} cases ({rate_b:.1f}%) on primary drivers.")
    print(f"  Methodological Scope: Evaluated on representative test profiles.")
    print(f"  Notice: Directional concordance was not independently quantified as a formal")
    print(f"  percentage across the entire population cohort.")
    print("=" * 75)

if __name__ == "__main__":
    main()
