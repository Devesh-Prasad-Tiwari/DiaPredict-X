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

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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


# ASGI Path Restoration Middleware for Vercel Serverless
class VercelPathMiddleware:
    """
    On Vercel, rewrite rules route traffic to the serverless function (e.g. /api/index).
    Vercel preserves the user's original URL path in the 'x-matched-path' header.
    This ASGI middleware restores the original path in scope so FastAPI routes match seamlessly.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            for name, value in scope.get("headers", []):
                if name.lower() == b"x-matched-path":
                    try:
                        matched = value.decode("utf-8").split("?")[0]
                        if matched:
                            scope["path"] = matched
                    except Exception:
                        pass
                    break
        await self.app(scope, receive, send)


app.add_middleware(VercelPathMiddleware)


@app.exception_handler(404)
async def custom_404_handler(request: Request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "detail": "Not Found",
            "requested_path": request.url.path,
            "scope_path": request.scope.get("path"),
            "scope_root_path": request.scope.get("root_path"),
            "headers": {k: v for k, v in request.headers.items() if "auth" not in k.lower() and "cookie" not in k.lower()}
        }
    )


@app.middleware("http")
async def enforce_cache_control_and_isolation(request: Request, call_next):
    """
    Strict isolation middleware for DiaPredict-X.
    Prevents browsers from caching HTML pages or serving stale/foreign content
    from other applications running on localhost / 127.0.0.1.
    """
    response = await call_next(request)
    content_type = response.headers.get("content-type", "")
    # For HTML pages, API routes, and static assets, enforce strict no-cache headers and project identity
    if "text/html" in content_type or request.url.path.startswith("/api") or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        response.headers["X-Project"] = "DiaPredict-X"
    return response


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
HTML_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
    "X-Project": "DiaPredict-X"
}


def serve_html(filepath: str) -> FileResponse:
    """Helper to serve HTML pages with mandatory anti-caching & project isolation headers."""
    return FileResponse(filepath, headers=HTML_NO_CACHE_HEADERS)


if os.path.exists(FRONTEND_DIR):
    # Mount static assets (CSS, JS, images)
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    # Mount pages directory so /pages/xxx.html works
    pages_dir = os.path.join(FRONTEND_DIR, "pages")
    if os.path.exists(pages_dir):
        app.mount("/pages", StaticFiles(directory=pages_dir, html=True), name="pages")

    # Clean Top-Level Page Routes with Home Aliases
    @app.get("/")
    @app.get("/home")
    @app.get("/dashboard")
    @app.get("/index")
    @app.get("/index.html")
    async def serve_home():
        return serve_html(os.path.join(FRONTEND_DIR, "index.html"))

    @app.get("/assessment")
    async def serve_assessment():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "assessment.html"))

    @app.get("/results")
    async def serve_results():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "results.html"))

    @app.get("/explainability")
    async def serve_explainability():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "explainability.html"))

    @app.get("/simulator")
    async def serve_simulator():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "simulator.html"))

    @app.get("/recommendations")
    async def serve_recommendations():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "recommendations.html"))

    @app.get("/history")
    async def serve_history():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "history.html"))

    @app.get("/about")
    async def serve_about():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "about.html"))

    # CDC Lifestyle Page Routes
    @app.get("/cdc/assessment")
    async def serve_cdc_assessment():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "cdc_assessment.html"))

    @app.get("/cdc/results")
    async def serve_cdc_results():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "cdc_results.html"))

    @app.get("/cdc/explainability")
    async def serve_cdc_explainability():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "cdc_explainability.html"))

    @app.get("/cdc/simulator")
    async def serve_cdc_simulator():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "cdc_simulator.html"))

    @app.get("/cdc/recommendations")
    async def serve_cdc_recommendations():
        return serve_html(os.path.join(FRONTEND_DIR, "pages", "cdc_recommendations.html"))


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 70)
    print("DiaPredict-X Clinical AI Platform")
    print("Serving on canonical URL: http://localhost:8000/")
    print("=" * 70 + "\n")
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)


