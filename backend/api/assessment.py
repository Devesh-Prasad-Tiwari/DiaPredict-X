"""
DiaPredict-X: Assessment API Router
Module: backend/api/assessment.py
"""

from fastapi import APIRouter, HTTPException, Depends
from backend.schemas import ClinicalQuestionnaire, AssessmentRequest
from backend.services import DiaPredictService

router = APIRouter(prefix="/api/assessment", tags=["Assessment"])


def get_service() -> DiaPredictService:
    return DiaPredictService.get_instance()


@router.post("/predict")
async def run_risk_prediction(
    request: AssessmentRequest,
    service: DiaPredictService = Depends(get_service)
):
    """
    Submits a completed 16-parameter clinical screening questionnaire:
    1. Validates inputs and types.
    2. Runs inference using Random Forest champion pipeline.
    3. Computes calibrated positive-class probability.
    4. Computes patient-specific SHAP attribution waterfall data.
    5. Persists the assessment anonymously to SQLite history.
    """
    try:
        canonical_inputs = request.patient_inputs.to_canonical_dict()
        result = service.predict(
            inputs=canonical_inputs,
            save_history=True,
            notes=request.notes or "Web Questionnaire Submission"
        )
        return {
            "status": "success",
            "data": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.get("/presets")
async def get_assessment_presets(service: DiaPredictService = Depends(get_service)):
    """Returns curated representative patient profiles for demonstration and testing."""
    return {
        "status": "success",
        "data": service.get_presets()
    }

