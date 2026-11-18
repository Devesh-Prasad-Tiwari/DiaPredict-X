"""
DiaPredict-X: Explainable AI (XAI) API Router
Module: backend/api/explainability.py
"""

from fastapi import APIRouter, HTTPException, Depends
from backend.schemas import SHAPExplanationRequest, LIMEExplanationRequest
from backend.services import DiaPredictService

router = APIRouter(prefix="/api/explainability", tags=["Explainable AI"])


def get_service() -> DiaPredictService:
    return DiaPredictService.get_instance()


@router.post("/shap")
async def get_patient_shap(
    request: SHAPExplanationRequest,
    service: DiaPredictService = Depends(get_service)
):
    """
    Computes local SHAP TreeExplainer attributions for a patient profile.
    Returns:
    - Baseline probability E[f(x)]
    - Final predicted risk probability
    - Additive feature contributions (positive vs negative)
    - Efficiency verification
    """
    try:
        explanation = service.explain_shap(request.inputs)
        return {
            "status": "success",
            "data": explanation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP explanation failed: {str(e)}")


@router.get("/global")
async def get_global_shap(service: DiaPredictService = Depends(get_service)):
    """Returns global cohort mean absolute SHAP importance rankings across 520 patients."""
    try:
        global_shap = service.get_global_shap()
        return {
            "status": "success",
            "data": global_shap
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Global SHAP calculation failed: {str(e)}")


@router.post("/lime")
async def get_patient_lime(
    request: LIMEExplanationRequest,
    service: DiaPredictService = Depends(get_service)
):
    """
    Computes local interpretable linear surrogate weights via LimeTabularExplainer.
    Returns:
    - Surrogate rule weights
    - Direction (Increases vs Decreases Risk)
    - Feature impact rankings
    """
    try:
        lime_res = service.explain_lime(request.inputs, num_features=request.num_features)
        return {
            "status": "success",
            "data": lime_res
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LIME explanation failed: {str(e)}")

