"""
DiaPredict-X: Personalized Recommendations API Router
Module: backend/api/recommendations.py
"""

from fastapi import APIRouter, HTTPException, Depends
from backend.schemas import RecommendationRequest
from backend.services import DiaPredictService

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])


def get_service() -> DiaPredictService:
    return DiaPredictService.get_instance()


@router.post("/generate")
async def generate_recommendations(
    request: RecommendationRequest,
    service: DiaPredictService = Depends(get_service)
):
    """
    Generates tailored, evidence-conscious educational guidance categorized across 5 clinical lifestyle domains:
    - Clinical Screening & Medical Consultation
    - Healthy Eating & Nutrition Education
    - Physical Activity & Exercise Guidelines
    - Weight Management & Metabolic Wellness
    - Microvascular, Cutaneous & Neurological Awareness
    """
    try:
        recs = service.get_recommendations(
            inputs=request.inputs,
            probability=request.predicted_probability,
            prediction_label=request.prediction_label
        )
        return {
            "status": "success",
            "data": recs
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation generation error: {str(e)}")

