"""
DiaPredict-X: CDC Lifestyle Assessment API Router
Module: backend/api/cdc.py

Exposes endpoints for CDC Lifestyle-based machine learning assessment:
- POST /api/cdc/assessment/predict
- POST /api/cdc/explainability/shap
- POST /api/cdc/explainability/lime
- POST /api/cdc/simulation/run
- POST /api/cdc/recommendations/generate
- GET  /api/cdc/history
- GET  /api/cdc/metadata
- GET  /api/cdc/presets
- GET  /api/cdc/global-shap
"""

from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Query
from backend.services import DiaPredictService
from backend.schemas import (
    CDCAssessmentRequest,
    CDCSimulationRequest,
    CDCRecommendationRequest,
    CDCLIMEExplanationRequest,
    CDCSHAPExplanationRequest
)

router = APIRouter(prefix="/api/cdc", tags=["CDC Lifestyle Assessment"])


@router.post("/assessment/predict")
async def predict_cdc_assessment(payload: CDCAssessmentRequest):
    """Runs champion CDC XGBoost pipeline prediction on 21 lifestyle health indicators."""
    service = DiaPredictService.get_instance()
    try:
        inputs_dict = payload.get_inputs_dict()
        result = service.predict_cdc(inputs_dict, save_history=True, notes=payload.notes or "CDC Web Assessment")
        return {
            "status": "success",
            "data": result
        }
    except KeyError as e:
        raise HTTPException(status_code=422, detail=f"Missing feature: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.post("/explainability/shap")
async def explain_cdc_shap(payload: CDCSHAPExplanationRequest):
    """Generates individual SHAP waterfall attribution for CDC health indicators."""
    service = DiaPredictService.get_instance()
    try:
        res = service.explain_cdc_shap(payload.inputs)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP explanation error: {str(e)}")


@router.post("/explainability/lime")
async def explain_cdc_lime(payload: CDCLIMEExplanationRequest):
    """Generates local LIME surrogate explanation for CDC health indicators."""
    service = DiaPredictService.get_instance()
    try:
        res = service.explain_cdc_lime(payload.inputs, num_features=payload.num_features)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LIME explanation error: {str(e)}")


@router.get("/global-shap")
async def get_cdc_global_shap():
    """Returns precomputed global SHAP feature importance for CDC dataset."""
    service = DiaPredictService.get_instance()
    return service.get_cdc_global_shap()


@router.post("/simulation/run")
async def run_cdc_simulation(payload: CDCSimulationRequest):
    """Runs What-If sensitivity simulation comparing baseline and modified CDC indicators."""
    service = DiaPredictService.get_instance()
    try:
        res = service.run_cdc_simulation(
            baseline_inputs=payload.baseline_inputs,
            modified_inputs=payload.modified_inputs,
            notes=payload.notes or "CDC What-If Simulator Run"
        )
        return res
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation error: {str(e)}")


@router.post("/recommendations/generate")
async def generate_cdc_recommendations(payload: CDCRecommendationRequest):
    """Generates evidence-conscious personalized educational recommendations for CDC indicators."""
    service = DiaPredictService.get_instance()
    try:
        res = service.get_cdc_recommendations(
            inputs=payload.inputs,
            predicted_probability=payload.predicted_probability
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation error: {str(e)}")


@router.get("/history")
async def get_cdc_assessment_history(limit: int = Query(default=50, ge=1, le=200)):
    """Retrieves past CDC lifestyle assessments and What-If simulations from SQLite."""
    service = DiaPredictService.get_instance()
    records = service.get_cdc_history(limit=limit)
    return {
        "status": "success",
        "total_records": len(records),
        "data": records
    }


@router.get("/presets")
async def get_cdc_presets():
    """Returns curated CDC clinical profiles for testing and interactive exploration."""
    service = DiaPredictService.get_instance()
    presets = service.get_cdc_presets()
    return {
        "status": "success",
        "data": presets
    }


@router.get("/metadata")
async def get_cdc_metadata():
    """Returns CDC champion model performance metrics and training profile."""
    service = DiaPredictService.get_instance()
    meta = service.get_cdc_metadata()
    return {
        "status": "success",
        "metadata": meta
    }

