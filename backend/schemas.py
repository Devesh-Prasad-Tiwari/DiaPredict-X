"""
DiaPredict-X: FastAPI Request & Response Schemas
Module: backend/schemas.py

Pydantic validation schemas for all clinical questionnaire inputs,
prediction requests, simulation payloads, and API responses.
"""

from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field, field_validator


class ClinicalQuestionnaire(BaseModel):
    """
    Standard 16-parameter clinical screening questionnaire.
    Accepts both canonical column names and flexible case representations.
    """
    Age: int = Field(..., ge=1, le=120, description="Patient chronological age in years")
    Gender: str = Field(..., description="Biological sex: 'Male' or 'Female'")
    Polyuria: str = Field(..., description="Excessive urination: 'Yes' or 'No'")
    Polydipsia: str = Field(..., description="Excessive thirst: 'Yes' or 'No'")
    sudden_weight_loss: str = Field(..., alias="sudden weight loss", description="Involuntary weight loss: 'Yes' or 'No'")
    weakness: str = Field(..., description="Chronic fatigue or weakness: 'Yes' or 'No'")
    Polyphagia: str = Field(..., description="Excessive hunger: 'Yes' or 'No'")
    Genital_thrush: str = Field(..., alias="Genital thrush", description="Recurrent yeast infection: 'Yes' or 'No'")
    visual_blurring: str = Field(..., alias="visual blurring", description="Episodes of fuzzy vision: 'Yes' or 'No'")
    Itching: str = Field(..., description="Persistent pruritus: 'Yes' or 'No'")
    Irritability: str = Field(..., description="Mood fluctuations: 'Yes' or 'No'")
    delayed_healing: str = Field(..., alias="delayed healing", description="Slow wound repair: 'Yes' or 'No'")
    partial_paresis: str = Field(..., alias="partial paresis", description="Muscle weakness: 'Yes' or 'No'")
    muscle_stiffness: str = Field(..., alias="muscle stiffness", description="Muscle inflexibility: 'Yes' or 'No'")
    Alopecia: str = Field(..., description="Hair thinning or loss: 'Yes' or 'No'")
    Obesity: str = Field(..., description="BMI >= 30 kg/m²: 'Yes' or 'No'")

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "Age": 48,
                "Gender": "Female",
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
        }
    }

    @field_validator("Gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        norm = str(v).strip().capitalize()
        if norm not in ["Male", "Female"]:
            raise ValueError("Gender must be 'Male' or 'Female'.")
        return norm

    @field_validator(
        "Polyuria", "Polydipsia", "sudden_weight_loss", "weakness",
        "Polyphagia", "Genital_thrush", "visual_blurring", "Itching",
        "Irritability", "delayed_healing", "partial_paresis", "muscle_stiffness",
        "Alopecia", "Obesity"
    )
    @classmethod
    def validate_binary_symptom(cls, v: str) -> str:
        norm = str(v).strip().capitalize()
        if norm not in ["Yes", "No"]:
            raise ValueError("Symptom value must be 'Yes' or 'No'.")
        return norm

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Returns dictionary formatted to match exact model feature columns."""
        return {
            "Age": int(self.Age),
            "Gender": self.Gender,
            "Polyuria": self.Polyuria,
            "Polydipsia": self.Polydipsia,
            "sudden weight loss": self.sudden_weight_loss,
            "weakness": self.weakness,
            "Polyphagia": self.Polyphagia,
            "Genital thrush": self.Genital_thrush,
            "visual blurring": self.visual_blurring,
            "Itching": self.Itching,
            "Irritability": self.Irritability,
            "delayed healing": self.delayed_healing,
            "partial paresis": self.partial_paresis,
            "muscle stiffness": self.muscle_stiffness,
            "Alopecia": self.Alopecia,
            "Obesity": self.Obesity,
        }


class AssessmentRequest(BaseModel):
    """Assessment submission with optional patient notes."""
    patient_inputs: ClinicalQuestionnaire
    notes: Optional[str] = "Web Assessment Submission"


class SimulationRequest(BaseModel):
    """What-If scenario request comparing baseline and modified questionnaires."""
    baseline_inputs: Dict[str, Any]
    modified_inputs: Dict[str, Any]
    save_to_history: bool = True
    notes: Optional[str] = "What-If Simulation Web Run"


class RecommendationRequest(BaseModel):
    """Request schema for generating evidence-based prevention recommendations."""
    inputs: Dict[str, Any]
    predicted_probability: float = Field(..., ge=0.0, le=1.0)
    prediction_label: str


class LIMEExplanationRequest(BaseModel):
    """Request schema for LIME local surrogate explanations."""
    inputs: Dict[str, Any]
    num_features: int = Field(default=8, ge=3, le=16)


class SHAPExplanationRequest(BaseModel):
    """Request schema for SHAP local waterfall explanations."""
    inputs: Dict[str, Any]


# =============================================================================
# CDC Lifestyle-Based Assessment Schemas (System B)
# =============================================================================

class CDCQuestionnaire(BaseModel):
    """
    Standard 21-parameter CDC BRFSS lifestyle health questionnaire.
    Strictly enforces valid boundary ranges and integer/float formats.
    """
    HighBP: int = Field(..., ge=0, le=1, description="High Blood Pressure: 0=No, 1=Yes")
    HighChol: int = Field(..., ge=0, le=1, description="High Cholesterol: 0=No, 1=Yes")
    CholCheck: int = Field(..., ge=0, le=1, description="Cholesterol checked within 5 yrs: 0=No, 1=Yes")
    BMI: float = Field(..., ge=12.0, le=98.0, description="Body Mass Index (kg/m²), 12.0 - 98.0")
    Smoker: int = Field(..., ge=0, le=1, description="Smoked >= 100 cigarettes in lifetime: 0=No, 1=Yes")
    Stroke: int = Field(..., ge=0, le=1, description="Ever diagnosed with stroke: 0=No, 1=Yes")
    HeartDiseaseorAttack: int = Field(..., ge=0, le=1, description="Coronary heart disease or MI: 0=No, 1=Yes")
    PhysActivity: int = Field(..., ge=0, le=1, description="Physical activity in past 30 days: 0=No, 1=Yes")
    Fruits: int = Field(..., ge=0, le=1, description="Consumes fruit >= 1 time per day: 0=No, 1=Yes")
    Veggies: int = Field(..., ge=0, le=1, description="Consumes vegetables >= 1 time per day: 0=No, 1=Yes")
    HvyAlcoholConsump: int = Field(..., ge=0, le=1, description="Heavy alcohol consumption: 0=No, 1=Yes")
    AnyHealthcare: int = Field(..., ge=0, le=1, description="Has any health care coverage: 0=No, 1=Yes")
    NoDocbcCost: int = Field(..., ge=0, le=1, description="Could not see doctor due to cost: 0=No, 1=Yes")
    GenHlth: int = Field(..., ge=1, le=5, description="General Health: 1=Excellent to 5=Poor")
    MentHlth: int = Field(..., ge=0, le=30, description="Days of poor mental health in past 30 days (0-30)")
    PhysHlth: int = Field(..., ge=0, le=30, description="Days of physical illness/injury in past 30 days (0-30)")
    DiffWalk: int = Field(..., ge=0, le=1, description="Serious difficulty walking/climbing stairs: 0=No, 1=Yes")
    Sex: int = Field(..., ge=0, le=1, description="Biological sex: 0=Female, 1=Male")
    Age: int = Field(..., ge=1, le=13, description="13 Age Categories: 1=18-24 to 13=80+")
    Education: int = Field(..., ge=1, le=6, description="Education Level: 1=Never/Kindergarten to 6=College 4+ yrs")
    Income: int = Field(..., ge=1, le=8, description="Income Bracket: 1=<$10k to 8=>$75k")

    def to_canonical_dict(self) -> Dict[str, Any]:
        """Returns dictionary formatted with the exact 21 CDC input feature names."""
        return {
            "HighBP": int(self.HighBP),
            "HighChol": int(self.HighChol),
            "CholCheck": int(self.CholCheck),
            "BMI": float(round(self.BMI, 1)),
            "Smoker": int(self.Smoker),
            "Stroke": int(self.Stroke),
            "HeartDiseaseorAttack": int(self.HeartDiseaseorAttack),
            "PhysActivity": int(self.PhysActivity),
            "Fruits": int(self.Fruits),
            "Veggies": int(self.Veggies),
            "HvyAlcoholConsump": int(self.HvyAlcoholConsump),
            "AnyHealthcare": int(self.AnyHealthcare),
            "NoDocbcCost": int(self.NoDocbcCost),
            "GenHlth": int(self.GenHlth),
            "MentHlth": int(self.MentHlth),
            "PhysHlth": int(self.PhysHlth),
            "DiffWalk": int(self.DiffWalk),
            "Sex": int(self.Sex),
            "Age": int(self.Age),
            "Education": int(self.Education),
            "Income": int(self.Income)
        }


class CDCAssessmentRequest(BaseModel):
    """CDC Assessment submission payload."""
    patient_inputs: Optional[CDCQuestionnaire] = None
    inputs: Optional[Dict[str, Any]] = None
    notes: Optional[str] = "CDC Lifestyle Assessment"

    def get_inputs_dict(self) -> Dict[str, Any]:
        if self.patient_inputs:
            return self.patient_inputs.to_canonical_dict()
        elif self.inputs:
            return self.inputs
        raise ValueError("Must provide either 'patient_inputs' or 'inputs'")


class CDCSimulationRequest(BaseModel):
    """What-If scenario request comparing baseline and modified CDC survey inputs."""
    baseline_inputs: Dict[str, Any]
    modified_inputs: Dict[str, Any]
    notes: Optional[str] = "CDC What-If Simulator Run"


class CDCRecommendationRequest(BaseModel):
    """Request schema for generating CDC educational recommendations."""
    inputs: Dict[str, Any]
    predicted_probability: Optional[float] = None


class CDCLIMEExplanationRequest(BaseModel):
    """Request schema for CDC LIME local explanations."""
    inputs: Dict[str, Any]
    num_features: int = Field(default=10, ge=3, le=21)


class CDCSHAPExplanationRequest(BaseModel):
    """Request schema for CDC SHAP explanations."""
    inputs: Dict[str, Any]

