"""
DiaPredict-X: What-If Simulation API Router
Module: backend/api/simulation.py
"""

from fastapi import APIRouter, HTTPException, Depends
from backend.schemas import SimulationRequest
from backend.services import DiaPredictService

router = APIRouter(prefix="/api/simulation", tags=["What-If Simulator"])


def get_service() -> DiaPredictService:
    return DiaPredictService.get_instance()


@router.post("/run")
async def run_what_if_simulation(
    request: SimulationRequest,
    service: DiaPredictService = Depends(get_service)
):
    """
    Executes an algorithmic sensitivity comparison between baseline and modified inputs:
    1. Validates both input dictionaries.
    2. Computes baseline vs modified model predictions & probabilities.
    3. Calculates absolute probability-point and relative percentage shifts.
    4. Computes SHAP attribution shift decomposition for modified features.
    5. Optionally records simulation into SQLite history.
    """
    try:
        sim_res = service.run_simulation(
            baseline_inputs=request.baseline_inputs,
            modified_inputs=request.modified_inputs,
            save_to_history=request.save_to_history,
            notes=request.notes or "What-If Simulator Web Run"
        )
        return {
            "status": "success",
            "data": sim_res
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation error: {str(e)}")

