from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.internal import router as internal_router
from app.core.config import settings
from app.core.logging import configure_logging
from app.core.middleware import (
    CorrelationIdMiddleware,
    RequestSizeLimitMiddleware,
)
from app.services.qdrant.client import MediAssistQdrantClient


configure_logging(settings.app_log_level)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
)

app.add_middleware(CorrelationIdMiddleware)
app.add_middleware(
    RequestSizeLimitMiddleware,
    max_request_size_bytes=settings.app_max_request_size_bytes,
)
app.include_router(internal_router)


@app.get("/health")
async def health() -> dict:
    return {
        "success": True,
        "status": "running",
        "service": settings.app_name,
    }


@app.get("/ready")
async def ready() -> JSONResponse:
    errors: list[str] = []

    try:
        settings.processing_limits
    except ValueError:
        errors.append("processing_limits")

    try:
        temporary_directory = settings.temporary_directory
        temporary_directory.mkdir(parents=True, exist_ok=True)
        if not temporary_directory.is_dir():
            errors.append("temporary_storage")
    except OSError:
        errors.append("temporary_storage")

    if not settings.internal_auth_is_configured:
        errors.append("internal_auth")

    if settings.qdrant_required:
        try:
            qdrant = MediAssistQdrantClient(settings)
            qdrant.check_connection()
        except Exception:
            errors.append("qdrant")

    if settings.app_env == "production" and not settings.production_security_is_valid:
        errors.append("production_security")

    if errors:
        logger.warning(
            "Readiness check failed",
            extra={"correlation_id": "readiness"},
        )
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "status": "not_ready",
                "errors": errors,
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "status": "ready",
        },
    )


@app.exception_handler(Exception)
async def safe_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.exception(
        "Unhandled application exception",
        extra={
            "correlation_id": getattr(
                request.state,
                "correlation_id",
                None,
            )
        },
    )
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred.",
            },
        },
    )
