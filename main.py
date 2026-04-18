import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from routers.trace import router as trace_router
from routers.hypothesize import router as hypothesize_router
from db.audit_store import AuditStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.audit_store = AuditStore()
    logger.info("Starting ComplianceForge Inference Audit")
    yield
    app.state.audit_store.close()
    logger.info("Shutting down ComplianceForge Inference Audit")


app = FastAPI(
    title="ComplianceForge Inference Audit",
    description="Circuit-level attribution and explainability for EU AI Act Art. 13 compliance",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(trace_router, prefix="")
app.include_router(hypothesize_router, prefix="")


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "inference-audit",
        "version": "0.1.0",
    }


@app.get("/")
async def root():
    return {
        "service": "inference-audit",
        "title": "ComplianceForge Inference Audit",
        "version": "0.1.0",
        "description": "Circuit-level attribution and explainability for EU AI Act Art. 13 compliance",
        "docs": "/docs",
        "health": "/health",
    }
