"""
AI Research & Knowledge Assistant — FastAPI entry point.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Swagger UI: http://localhost:8000/docs
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.database.base import init_db
from routes import document_routes, search_routes, analysis_routes, analytics_routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")

app = FastAPI(
    title="AI Research & Knowledge Assistant",
    description="RAG-powered document intelligence API with citations, comparison, "
                "summarization, TensorFlow classification, and conversation memory.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    logger.info("Initializing database...")
    init_db()
    logger.info("Startup complete.")


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "AI Research & Knowledge Assistant"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


app.include_router(document_routes.router)
app.include_router(search_routes.router)
app.include_router(analysis_routes.router)
app.include_router(analytics_routes.router)
