"""
DiaPredict-X: Personalized Educational Recommendation Engine
Module: src/recommendation_engine.py

Provides evidence-conscious, non-diagnostic educational information based on questionnaire inputs:
- Clinical screening & medical consultation guidance.
- Healthy eating & dietary education.
- Physical activity & aerobic exercise guidelines.
- Weight management & metabolic wellness information.
- Microvascular, cutaneous, and neuropathic preventive awareness.

Strict Regulatory Compliance:
- Non-diagnostic: does not diagnose, prescribe, or provide treatment plans.
- Non-prescriptive: emphasizes licensed physician consultation.
- Evidence-conscious: references standard preventive medicine frameworks (ADA, WHO, CDC).
"""

from typing import Dict, List, Any, Optional

DISCLAIMER_TEXT = (
    "EDUCATIONAL DISCLAIMER: DiaPredict-X is an artificial intelligence screening support "
    "and risk-stratification system. The educational guidance provided here is strictly for "
    "informational and awareness purposes. It DOES NOT constitute a medical diagnosis, treatment plan, "
    "or prescription. Only a licensed physician or healthcare professional can diagnose diabetes or "
    "prescribe clinical interventions. If concerning symptoms persist, seek prompt medical care."
)


def generate_educational_recommendations(
    inputs: Dict[str, Any],
    predicted_probability: float,
    prediction_label: str
) -> Dict[str, Any]:
    """
    Generates tailored, evidence-conscious educational guidance categorized by clinical risk domain.
    """
    recommendations = []
    cardinal_symptoms = []
    
    # Check cardinal osmotic diuresis symptoms
    if str(inputs.get("Polyuria", "")).lower() in ["yes", "1", "true"]:
        cardinal_symptoms.append("Polyuria (Frequent or excessive urination)")
    if str(inputs.get("Polydipsia", "")).lower() in ["yes", "1", "true"]:
        cardinal_symptoms.append("Polydipsia (Excessive or unquenchable thirst)")
    if str(inputs.get("sudden weight loss", "")).lower() in ["yes", "1", "true"]:
        cardinal_symptoms.append("Sudden involuntary weight loss")

    # Determine alert tier
    if len(cardinal_symptoms) >= 1 or predicted_probability >= 0.70:
        alert_tier = "High Clinical Consultation Priority"
        alert_color = "#d9534f"
    elif predicted_probability >= 0.40:
        alert_tier = "Moderate Clinical Awareness Tier"
        alert_color = "#f0ad4e"
    else:
        alert_tier = "General Preventive Health Tier"
        alert_color = "#5cb85c"

    # 1. Category: Clinical Screening & Physician Consultation
    if cardinal_symptoms:
        symptom_list_str = ", ".join(cardinal_symptoms)
        recommendations.append({
            "category": "Clinical Screening & Medical Consultation",
            "priority": "High",
            "title": "Prompt Diagnostic Evaluation Recommended",
            "guidance": (
                f"Your assessment indicates the presence of hallmark glycemic symptoms: {symptom_list_str}. "
                "These symptoms frequently reflect osmotic diuresis caused by elevated blood glucose. "
                "It is strongly recommended to schedule a formal medical consultation with a primary care physician "
                "or endocrinologist for definitive laboratory diagnostic testing (Fasting Blood Glucose, HbA1c, or Oral Glucose Tolerance Test)."
            ),
            "evidence_reference": "American Diabetes Association (ADA) Standards of Care in Diabetes (2024)"
        })
    elif predicted_probability >= 0.50:
        recommendations.append({
            "category": "Clinical Screening & Medical Consultation",
            "priority": "Moderate",
            "title": "Routine Preventive Glycemic Screening",
            "guidance": (
                "Even in the absence of acute symptoms, your multi-factor profile indicates an elevated baseline risk. "
                "The ADA recommends periodic HbA1c or Fasting Blood Glucose screening every 1–3 years for individuals "
                "with multiple metabolic or demographic risk factors to identify prediabetes early."
            ),
            "evidence_reference": "ADA Standards of Care - Screening for Prediabetes and Type 2 Diabetes"
        })
    else:
        recommendations.append({
            "category": "Clinical Screening & Medical Consultation",
            "priority": "Routine",
            "title": "Periodic Health Maintenance",
            "guidance": (
                "Continue standard periodic wellness checkups with your physician. Routine preventive health assessments "
                "allow timely baseline monitoring of blood pressure, lipid panels, and glycemic indicators."
            ),
            "evidence_reference": "CDC National Diabetes Prevention Program (NDPP)"
        })

    # 2. Category: Healthy Eating & Dietary Education
    recommendations.append({
        "category": "Healthy Eating & Nutrition Education",
        "priority": "Universal",
        "title": "Nutrient-Dense, Low-Glycemic Dietary Patterns",
        "guidance": (
            "Prioritize dietary patterns rich in dietary fiber (legumes, leafy vegetables, whole grains) and lean proteins. "
            "Evidence indicates that limiting sugar-sweetened beverages, refined carbohydrates, and ultra-processed foods "
            "supports stable postprandial glucose regulation and reduces insulin resistance."
        ),
        "evidence_reference": "World Health Organization (WHO) Guidelines on Healthy Diet & Glycemic Control"
    })

    # 3. Category: Physical Activity & Movement
    recommendations.append({
        "category": "Physical Activity Education",
        "priority": "Universal",
        "title": "Regular Moderate-Intensity Exercise & Reduced Sedentary Time",
        "guidance": (
            "Engage in at least 150 minutes of moderate-intensity aerobic physical activity per week (e.g., brisk walking, "
            "swimming, or cycling), combined with 2 or more sessions of resistance/strength training. Physical activity "
            "promotes GLUT4 glucose transporter translocation in skeletal muscle independently of insulin."
        ),
        "evidence_reference": "Physical Activity Guidelines for Americans (2nd Edition, HHS / ADA)"
    })

    # 4. Category: Weight Management & Metabolic Awareness
    is_obese = str(inputs.get("Obesity", "")).lower() in ["yes", "1", "true"]
    has_sudden_loss = str(inputs.get("sudden weight loss", "")).lower() in ["yes", "1", "true"]

    if has_sudden_loss:
        recommendations.append({
            "category": "Weight Management Education",
            "priority": "High",
            "title": "Involuntary Weight Loss Caution",
            "guidance": (
                "Involuntary or sudden weight loss in the presence of increased appetite or thirst is a critical symptom "
                "that should NOT be confused with healthy weight management. This can signal catabolic protein/fat breakdown "
                "due to lack of usable cellular glucose. Prompt clinical assessment is advised."
            ),
            "evidence_reference": "Endocrine Society Clinical Practice Guidelines"
        })
    elif is_obese:
        recommendations.append({
            "category": "Weight Management Education",
            "priority": "Moderate",
            "title": "Gradual, Sustainable Weight Management",
            "guidance": (
                "Clinical evidence from the landmark Diabetes Prevention Program (DPP) demonstrates that achieving a "
                "modest 5% to 7% reduction in body weight through gradual lifestyle modifications reduces the risk of "
                "developing type 2 diabetes by over 58% in adults with elevated risk."
            ),
            "evidence_reference": "Diabetes Prevention Program Outcomes Study (DPPOS, NEJM)"
        })
    else:
        recommendations.append({
            "category": "Weight Management Education",
            "priority": "Routine",
            "title": "Maintenance of Healthy Body Composition",
            "guidance": (
                "Maintain a stable, healthy weight through balanced nutrition and routine physical activity. "
                "Avoid crash diets; focus on sustainable habits that promote lean muscle mass and metabolic health."
            ),
            "evidence_reference": "CDC Healthy Weight Guidelines"
        })

    # 5. Category: Microvascular, Cutaneous & Neurological Wellness
    secondary_symptoms = []
    if str(inputs.get("visual blurring", "")).lower() in ["yes", "1", "true"]:
        secondary_symptoms.append("Visual blurring")
    if str(inputs.get("partial paresis", "")).lower() in ["yes", "1", "true"]:
        secondary_symptoms.append("Partial paresis or muscle weakness")
    if str(inputs.get("delayed healing", "")).lower() in ["yes", "1", "true"]:
        secondary_symptoms.append("Delayed wound healing")
    if str(inputs.get("Itching", "")).lower() in ["yes", "1", "true"]:
        secondary_symptoms.append("Persistent cutaneous itching")

    if secondary_symptoms:
        symptoms_text = ", ".join(secondary_symptoms)
        recommendations.append({
            "category": "Microvascular & Neurological Awareness",
            "priority": "Moderate",
            "title": "Sensory, Ophthalmic & Skin Care Awareness",
            "guidance": (
                f"You reported symptoms including: {symptoms_text}. Prolonged hyperglycemia can impact peripheral microcirculation, "
                "corneal refraction, and cutaneous barrier integrity. Mention these specific observations during your physician visit, "
                "and maintain diligent daily skin inspection and annual dilated eye examinations."
            ),
            "evidence_reference": "ADA Standards of Care - Microvascular Complications and Foot Care"
        })

    return {
        "alert_tier": alert_tier,
        "alert_color": alert_color,
        "predicted_probability": round(float(predicted_probability), 4),
        "prediction_label": str(prediction_label),
        "recommendations": recommendations,
        "disclaimer": DISCLAIMER_TEXT
    }

