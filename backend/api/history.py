"""
DiaPredict-X: Assessment History & Storage API Router
Module: backend/api/history.py
"""

import io
import csv
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response
from src.assessment_history import (
    list_assessments,
    get_assessment,
    delete_assessment,
    get_assessment_count
)

router = APIRouter(prefix="/api/history", tags=["Assessment History"])


@router.get("")
async def get_assessment_history(
    limit: int = Query(default=50, ge=1, le=200),
    search: Optional[str] = Query(default=None)
):
    """
    Lists anonymous historical assessments from SQLite database.
    Supports optional search filtering by assessment ID, diagnosis, or notes.
    """
    try:
        total_count = get_assessment_count()
        records = list_assessments(limit=limit)

        if search:
            q = search.lower().strip()
            records = [
                r for r in records
                if q in r["assessment_id"].lower()
                or q in str(r.get("baseline_prediction", "")).lower()
                or q in str(r.get("notes", "")).lower()
            ]

        # Format rows for display
        formatted_records = []
        for r in records:
            prob = r["baseline_probability"] * 100.0 if r["baseline_probability"] is not None else 0.0
            mod_p = f"{r['modified_probability']*100:.1f}%" if r["modified_probability"] is not None else None
            delta_str = f"{r['probability_delta']*100:+.1f} pp" if r["probability_delta"] is not None else None

            formatted_records.append({
                "assessment_id": r["assessment_id"],
                "created_at": r["created_at"],
                "baseline_probability": r["baseline_probability"],
                "baseline_probability_pct": round(prob, 1),
                "baseline_prediction": r["baseline_prediction"],
                "modified_probability": r["modified_probability"],
                "modified_probability_pct": mod_p,
                "probability_delta": r["probability_delta"],
                "probability_delta_str": delta_str,
                "notes": r.get("notes") or "Standard Assessment"
            })

        return {
            "status": "success",
            "total_count": total_count,
            "returned_count": len(formatted_records),
            "data": formatted_records
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.get("/export/csv")
async def export_history_csv():
    """Exports all stored assessment history records as a downloadable CSV file."""
    try:
        records = list_assessments(limit=1000)
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Assessment ID", "Created At (UTC)", "Baseline Probability (%)",
            "Baseline Prediction", "Modified Probability (%)", "Modified Prediction",
            "Probability Delta (pp)", "Notes"
        ])

        for r in records:
            b_p = f"{r['baseline_probability']*100:.2f}" if r['baseline_probability'] is not None else ""
            m_p = f"{r['modified_probability']*100:.2f}" if r['modified_probability'] is not None else ""
            d_p = f"{r['probability_delta']*100:+.2f}" if r['probability_delta'] is not None else ""
            writer.writerow([
                r["assessment_id"],
                r["created_at"],
                b_p,
                r["baseline_prediction"],
                m_p,
                r.get("modified_prediction") or "",
                d_p,
                r.get("notes") or ""
            ])

        csv_content = output.getvalue()
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_assessment_history.csv"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV export error: {str(e)}")


@router.get("/{assessment_id}")
async def get_assessment_detail(assessment_id: str):
    """Retrieves full inputs and simulation details for a specific assessment ID."""
    try:
        record = get_assessment(assessment_id)
        if not record:
            raise HTTPException(status_code=404, detail=f"Assessment {assessment_id} not found.")
        return {
            "status": "success",
            "data": record
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.delete("/{assessment_id}")
async def delete_assessment_record(assessment_id: str):
    """Deletes an assessment record by its unique ID."""
    try:
        deleted = delete_assessment(assessment_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Assessment {assessment_id} not found.")
        return {
            "status": "success",
            "message": f"Assessment {assessment_id} deleted successfully."
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

