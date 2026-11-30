"""
DiaPredict-X: CDC Personalized Educational Recommendation Engine
Module: src/cdc/recommendation_engine.py

Generates tailored, evidence-conscious educational guidance based on CDC lifestyle indicators:
- Healthy Eating (Fruits, Veggies, dietary balance)
- Physical Activity (Aerobic and muscle-strengthening guidelines)
- Weight Management (BMI risk tiers, sustainable energy balance)
- Cardiovascular & Metabolic Awareness (Blood pressure, cholesterol checks)
- Preventive Clinical Screening (HbA1c / FPG discussion with physician)
- General Health Consultation & Wellness

Strict Regulatory & Ethical Guardrails:
- Non-diagnostic: Does not diagnose diabetes or claim causal prevention.
- Non-prescriptive: Zero drug or medication recommendations.
- Non-judgmental: Socioeconomic factors (Income, Education) are NEVER used to make
  discriminatory or moralizing statements.
"""

from typing import Dict, List, Any, Optional, Tuple

CDC_RECOMMENDATION_DISCLAIMER = (
    "EDUCATIONAL DISCLAIMER: DiaPredict-X is an artificial intelligence screening support "
    "and risk-awareness tool. The educational information provided is strictly for general health literacy "
    "and preventive awareness. It DOES NOT constitute a medical diagnosis, clinical prognosis, or prescription. "
    "Modifying responses in a survey questionnaire does not guarantee physical prevention of disease. "
    "Always consult a licensed physician, registered dietitian, or qualified healthcare professional "
    "for personalized diagnostic testing and medical guidance."
)


def get_bmi_category(bmi: float) -> Tuple[str, str]:
    """Returns clinical BMI category and evidence description."""
    if bmi < 18.5:
        return "Underweight", "BMI is below 18.5. Nutritional density and medical evaluation are recommended."
    elif bmi < 25.0:
        return "Normal Weight", "BMI is in the healthy reference range (18.5 - 24.9)."
    elif bmi < 30.0:
        return "Overweight", "BMI indicates overweight status (25.0 - 29.9), which modestly increases metabolic strain."
    elif bmi < 35.0:
        return "Obesity Class I", "BMI indicates Class I obesity (30.0 - 34.9). Modest weight loss (5-7%) significantly improves insulin sensitivity."
    elif bmi < 40.0:
        return "Obesity Class II", "BMI indicates Class II obesity (35.0 - 39.9). Comprehensive lifestyle and medical support are advised."
    else:
        return "Obesity Class III", "BMI indicates Class III severe obesity (>= 40.0). Specialized clinical care is recommended."


def generate_cdc_recommendations(
    inputs: Dict[str, Any],
    predicted_probability: float,
    threshold: float = 0.1450
) -> Dict[str, Any]:
    """
    Generates personalized educational recommendations across 6 health domains.
    """
    recommendations = []
    priority_flags = []

    # 1. Determine Risk Tier
    if predicted_probability >= 0.50:
        risk_tier = "High Clinical Screening Priority"
        tier_color = "#dc2626" # red
        summary_text = (
            "Model-estimated risk is substantially elevated. A comprehensive in-person medical evaluation "
            "including laboratory blood glucose testing (HbA1c or Fasting Plasma Glucose) is strongly advised."
        )
    elif predicted_probability >= threshold:
        risk_tier = "Moderate Screening Awareness Tier"
        tier_color = "#f59e0b" # amber
        summary_text = (
            "Model-estimated risk meets or exceeds the optimal population screening threshold. "
            "Discussing preventive health screening and metabolic risk factors with a physician is recommended."
        )
    else:
        risk_tier = "General Preventive Health Tier"
        tier_color = "#10b981" # green
        summary_text = (
            "Model-estimated risk is currently low. Continuing proactive healthy lifestyle habits and regular "
            "routine health check-ups is recommended."
        )

    # 2. Domain: Weight Management
    bmi = float(inputs.get("BMI", 25.0))
    bmi_cat, bmi_desc = get_bmi_category(bmi)
    if bmi >= 25.0:
        priority_flags.append(f"Elevated BMI ({bmi:.1f} - {bmi_cat})")
        recommendations.append({
            "domain": "Weight Management",
            "priority": "High" if bmi >= 30.0 else "Medium",
            "title": f"Healthy Weight Awareness ({bmi_cat})",
            "guidance": (
                f"Your reported BMI is {bmi:.1f} ({bmi_cat}). According to the CDC National Diabetes Prevention "
                "Program (DPP), achieving a gradual, sustainable 5% to 7% body weight reduction combined with regular "
                "activity can reduce the risk of progressing to type 2 diabetes by up to 58% in high-risk individuals."
            ),
            "evidence_source": "CDC National Diabetes Prevention Program (DPP) & ADA Standards of Care"
        })
    else:
        recommendations.append({
            "domain": "Weight Management",
            "priority": "Low",
            "title": "Healthy Weight Maintenance",
            "guidance": (
                f"Your reported BMI is {bmi:.1f} ({bmi_cat}), which falls within the healthy reference range. "
                "Maintaining energy balance through nutrient-dense meals and regular physical movement supports long-term metabolic health."
            ),
            "evidence_source": "WHO Body Mass Index Guidelines"
        })

    # 3. Domain: Blood Pressure & Cholesterol Awareness
    high_bp = int(inputs.get("HighBP", 0))
    high_chol = int(inputs.get("HighChol", 0))
    chol_check = int(inputs.get("CholCheck", 1))

    if high_bp == 1 or high_chol == 1 or chol_check == 0:
        bp_chol_points = []
        if high_bp == 1:
            priority_flags.append("Hypertension History")
            bp_chol_points.append("regular blood pressure monitoring to maintain levels below 120/80 mmHg")
        if high_chol == 1:
            priority_flags.append("Hyperlipidemia History")
            bp_chol_points.append("routine lipid panel testing (LDL, HDL, triglycerides) and dietary fat quality review")
        if chol_check == 0:
            priority_flags.append("No Recent Cholesterol Check")
            bp_chol_points.append("scheduling a baseline fasting lipid test with your healthcare provider")

        recommendations.append({
            "domain": "Cardiovascular & Metabolic Awareness",
            "priority": "High",
            "title": "Blood Pressure & Lipid Health Management",
            "guidance": (
                "Hypertension and dyslipidemia frequently co-occur with insulin resistance as components of metabolic syndrome. "
                f"Key preventive steps include: {'; '.join(bp_chol_points)}. Discuss cardioprotective lifestyle strategies with your doctor."
            ),
            "evidence_source": "AHA / ACC Cardiovascular Prevention Guidelines"
        })

    # 4. Domain: Healthy Eating
    fruits = int(inputs.get("Fruits", 1))
    veggies = int(inputs.get("Veggies", 1))
    if fruits == 0 or veggies == 0:
        missing_items = []
        if fruits == 0: missing_items.append("daily fresh fruit")
        if veggies == 0: missing_items.append("daily non-starchy vegetables")

        recommendations.append({
            "domain": "Healthy Eating",
            "priority": "Medium",
            "title": "Dietary Diversity & Fiber Intake",
            "guidance": (
                f"Your responses indicate infrequent consumption of {', '.join(missing_items)}. "
                "Dietary fiber from whole vegetables, fruits, legumes, and whole grains slows gastric emptying and carbohydrate "
                "absorption, preventing postprandial glucose spikes. Emphasize colorful vegetables, berries, and low-glycemic plant foods."
            ),
            "evidence_source": "Dietary Guidelines for Americans (USDA / HHS)"
        })
    else:
        recommendations.append({
            "domain": "Healthy Eating",
            "priority": "Low",
            "title": "Dietary Fiber & Whole Foods",
            "guidance": (
                "You report consuming daily fruit and vegetables. Continuing to emphasize minimally processed, fiber-rich "
                "foods while minimizing ultra-processed foods and sugar-sweetened beverages provides vital metabolic protection."
            ),
            "evidence_source": "Mediterranean & DASH Dietary Pattern Studies"
        })

    # 5. Domain: Physical Activity
    phys_act = int(inputs.get("PhysActivity", 1))
    diff_walk = int(inputs.get("DiffWalk", 0))

    if phys_act == 0:
        priority_flags.append("Physical Inactivity")
        if diff_walk == 1:
            recommendations.append({
                "domain": "Physical Activity",
                "priority": "High",
                "title": "Accessible, Low-Impact Movement",
                "guidance": (
                    "You reported difficulty walking alongside limited routine physical activity. Low-impact movement—such as seated "
                    "resistance exercises, aquatic therapy, or gentle stretching—helps stimulate muscular glucose uptake independent "
                    "of insulin. Consult a physical therapist or clinician for an individualized, safe mobility plan."
                ),
                "evidence_source": "ADA Physical Activity / Mobility Accommodations"
            })
        else:
            recommendations.append({
                "domain": "Physical Activity",
                "priority": "High",
                "title": "Aerobic & Resistance Exercise Guidelines",
                "guidance": (
                    "Regular movement acts as a natural insulin sensitizer by stimulating GLUT4 transporter translocation in skeletal muscle. "
                    "Aim for at least 150 minutes per week of moderate-intensity aerobic exercise (e.g., brisk walking, cycling) spread over at least "
                    "3 days, with no more than 2 consecutive days without activity."
                ),
                "evidence_source": "Physical Activity Guidelines for Americans (HHS)"
            })

    # 6. Domain: Alcohol & Tobacco Harm Reduction
    smoker = int(inputs.get("Smoker", 0))
    alcohol = int(inputs.get("HvyAlcoholConsump", 0))

    if smoker == 1 or alcohol == 1:
        lifestyle_points = []
        if smoker == 1:
            priority_flags.append("Tobacco Use")
            lifestyle_points.append("Smoking directly impairs endothelial function, aggravates insulin resistance, and elevates vascular disease risk; cessation support is highly beneficial")
        if alcohol == 1:
            priority_flags.append("Heavy Alcohol Intake")
            lifestyle_points.append("Heavy alcohol consumption can disrupt hepatic glucose regulation, elevate triglycerides, and contribute excess caloric load")

        recommendations.append({
            "domain": "Tobacco & Substance Awareness",
            "priority": "Medium",
            "title": "Substance Harm Reduction",
            "guidance": f"Key health awareness areas: {'; '.join(lifestyle_points)}.",
            "evidence_source": "CDC Smoking & Diabetes Fact Sheets"
        })

    # 7. Domain: Clinical Screening & Physician Consultation
    gen_hlth = int(inputs.get("GenHlth", 1))
    no_doc_cost = int(inputs.get("NoDocbcCost", 0))

    screening_priority = "High" if (predicted_probability >= threshold or gen_hlth >= 4) else "Routine"
    screening_guidance = (
        "Discuss your metabolic health indicators with a primary care clinician. Standard diagnostic confirmatory tests include:\n"
        "1. Hemoglobin A1c (HbA1c): Reflects 2 to 3-month average plasma glucose (Normal: <5.7%, Prediabetes: 5.7%-6.4%, Diabetes: >=6.5%).\n"
        "2. Fasting Plasma Glucose (FPG): Glucose concentration after an 8-hour fast (Normal: <100 mg/dL, Prediabetes: 100-125 mg/dL, Diabetes: >=126 mg/dL).\n"
        "3. Oral Glucose Tolerance Test (OGTT): Evaluates post-challenge glucose clearance."
    )
    if no_doc_cost == 1:
        screening_guidance += (
            "\nNote: If healthcare costs present a barrier, explore local community health centers (FQHCs), "
            "free screening programs, or public preventive health clinics that offer sliding-scale diagnostic testing."
        )

    recommendations.append({
        "domain": "Preventive Clinical Screening",
        "priority": screening_priority,
        "title": "Primary Care Physician Consultation & Screening",
        "guidance": screening_guidance,
        "evidence_source": "American Diabetes Association (ADA) Clinical Diagnostic Standards"
    })

    return {
        "risk_tier": risk_tier,
        "tier_color": tier_color,
        "predicted_probability": predicted_probability,
        "threshold_used": threshold,
        "priority_flags": priority_flags,
        "summary": summary_text,
        "recommendations": recommendations,
        "disclaimer": CDC_RECOMMENDATION_DISCLAIMER
    }

