"""
DiaPredict-X: FastAPI Application Server
Module: backend/main.py

Central application entry point uniting:
- REST API Routers (Inference, XAI, What-If Simulation, Recommendations, Storage)
- Static file serving for modern HTML5, CSS3, and Vanilla JavaScript frontend
- Singleton service initialization via lifespan context manager
- Healthcare Clinical Blue & White UI delivery
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from backend.services import DiaPredictService
from backend.api import (
    assessment as assessment_router,
    explainability as explainability_router,
    simulation as simulation_router,
    recommendations as recommendations_router,
    history as history_router,
    cdc as cdc_router
)

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("diapredict.server")

BASE_DIR = r"C:\DiaPredict-X"
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Eagerly loads and caches all machine learning models and XAI engines on startup."""
    logger.info("Starting DiaPredict-X Application Server...")
    try:
        service = DiaPredictService.get_instance()
        logger.info("All DiaPredict-X services loaded and verified successfully.")
    except Exception as e:
        logger.critical("Error during service initialization: %s", e, exc_info=True)
        raise e
    yield
    logger.info("Shutting down DiaPredict-X Application Server.")


app = FastAPI(
    title="DiaPredict-X API",
    description="Explainable AI-Based Early Diabetes Risk Assessment & Personalized Prevention Simulation System",
    version="2.0.0",
    lifespan=lifespan
)

# CORS Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(assessment_router.router)
app.include_router(explainability_router.router)
app.include_router(simulation_router.router)
app.include_router(recommendations_router.router)
app.include_router(history_router.router)
app.include_router(cdc_router.router)


# -----------------------------------------------------------------------------
# System & Metadata Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/health")
async def health_check():
    """Health check endpoint verifying both models and system readiness."""
    service = DiaPredictService.get_instance()
    return {
        "status": "healthy",
        "models": {
            "system_a_symptoms": {
                "status": "loaded" if service.pipeline is not None else "failed",
                "model_type": "RandomForestClassifier",
                "features_count": 16
            },
            "system_b_cdc": {
                "status": "loaded" if service.cdc_pipeline is not None else "failed",
                "model_type": "XGBClassifier",
                "features_count": 21
            }
        },
        "symptom_model_loaded": service.pipeline is not None,
        "symptom_shap_ready": service.shap_explainer is not None,
        "symptom_lime_ready": service.lime_explainer is not None,
        "cdc_model_loaded": service.cdc_pipeline is not None,
        "cdc_shap_ready": service.cdc_shap_explainer is not None,
        "cdc_lime_ready": service.cdc_lime_explainer is not None,
        "cohort_patients": len(service.cohort_df)
    }


@app.get("/api/metadata")
async def get_model_metadata():
    """Returns trained symptom-based champion model performance metrics and validation profile."""
    service = DiaPredictService.get_instance()
    return {
        "status": "success",
        "metadata": service.get_metadata()
    }


# -----------------------------------------------------------------------------
# Frontend Static Asset & Page Routes
# -----------------------------------------------------------------------------
if os.path.exists(FRONTEND_DIR):
    # Mount static assets (CSS, JS, images)
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    # Mount pages directory so /pages/xxx.html works
    pages_dir = os.path.join(FRONTEND_DIR, "pages")
    if os.path.exists(pages_dir):
        app.mount("/pages", StaticFiles(directory=pages_dir, html=True), name="pages")

    # Clean Top-Level Page Routes
    @app.get("/")
    async def serve_home():
        index_file = os.path.join(FRONTEND_DIR, "index.html")
        return FileResponse(index_file)

    @app.get("/assessment")
    async def serve_assessment():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "assessment.html"))

    @app.get("/results")
    async def serve_results():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "results.html"))

    @app.get("/explainability")
    async def serve_explainability():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "explainability.html"))

    @app.get("/simulator")
    async def serve_simulator():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "simulator.html"))

    @app.get("/recommendations")
    async def serve_recommendations():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "recommendations.html"))

    @app.get("/history")
    async def serve_history():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "history.html"))

    @app.get("/about")
    async def serve_about():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "about.html"))

    # CDC Lifestyle Page Routes
    @app.get("/cdc/assessment")
    async def serve_cdc_assessment():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "cdc_assessment.html"))

    @app.get("/cdc/results")
    async def serve_cdc_results():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "cdc_results.html"))

    @app.get("/cdc/explainability")
    async def serve_cdc_explainability():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "cdc_explainability.html"))

    @app.get("/cdc/simulator")
    async def serve_cdc_simulator():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "cdc_simulator.html"))

    @app.get("/cdc/recommendations")
    async def serve_cdc_recommendations():
        return FileResponse(os.path.join(FRONTEND_DIR, "pages", "cdc_recommendations.html"))

