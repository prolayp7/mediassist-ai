from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas.chunking import ChunkingResult
from app.schemas.extraction import ExtractionResult
from app.schemas.ingestion import IngestionRequest, IngestionResult
from app.schemas.embedding import EmbeddingRunResult
from app.schemas.indexing import VectorIndexRequest, VectorIndexResult
from app.schemas.normalization import NormalizationResult
from app.security.internal_auth import (
    AuthenticatedInternalContext,
    require_internal_scope,
)
from app.security.internal_auth import (
    internal_identity_dependency,
)
from app.services.extraction.exceptions import (
    EncryptedPdfError,
    ExtractionError,
)
from app.services.extraction.extraction_service import ExtractionService
from app.services.normalization.exceptions import NormalizationError
from app.services.normalization.normalization_service import NormalizationService
from app.services.chunking.chunking_service import ChunkingService
from app.services.chunking.exceptions import ChunkingError
from app.services.ingestion.exceptions import IngestionError
from app.services.ingestion.ingestion_service import IngestionService
from app.services.indexing.exceptions import IndexingError
from app.services.indexing.indexing_service import VectorIndexingService
from app.services.qdrant.client import MediAssistQdrantClient


router = APIRouter(prefix="/internal/v1")
extraction_service = ExtractionService(settings)
normalization_service = NormalizationService(settings)
chunking_service = ChunkingService(settings)
qdrant_client = MediAssistQdrantClient(settings)
indexing_service = VectorIndexingService(
    settings,
    qdrant_client,
)
ingestion_service = IngestionService(
    settings,
    extraction_service,
    normalization_service,
    chunking_service,
)


@router.post("/auth-check")
async def auth_check(
    identity: AuthenticatedInternalContext = internal_identity_dependency,
) -> dict:
    return {
        "success": True,
        "data": {
            "subject": identity.subject,
            "scopes": list(identity.scopes),
        },
    }


@router.post(
    "/extraction",
    response_model=ExtractionResult,
)
async def extract_document(
    document_id: str = Form(...),
    version_id: str = Form(...),
    document_format: str = Form(...),
    file: UploadFile = File(...),
    identity: AuthenticatedInternalContext = Depends(
        require_internal_scope("knowledge:file:read")
    ),
) -> ExtractionResult:
    del identity

    try:
        content = await file.read(
            settings.extraction_max_file_size_bytes + 1
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "INVALID_DOCUMENT",
                "message": "The document could not be read.",
            },
        ) from exc
    finally:
        await file.close()

    if len(content) > settings.extraction_max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "code": "INPUT_TOO_LARGE",
                "message": "The document exceeds the configured extraction limit.",
            },
        )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                extraction_service.extract,
                document_id=document_id,
                version_id=version_id,
                document_format=document_format,
                content=content,
            ),
            timeout=settings.extraction_processing_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROCESSING_TIMEOUT",
                "message": "The document extraction timed out.",
            },
        ) from exc
    except EncryptedPdfError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc


@router.post(
    "/indexing",
    response_model=VectorIndexResult,
)
async def index_vectors(
    request: VectorIndexRequest,
    embedding_run: EmbeddingRunResult,
    identity: AuthenticatedInternalContext = Depends(
        require_internal_scope("knowledge:file:read")
    ),
) -> VectorIndexResult:
    del identity

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                indexing_service.index,
                request,
                embedding_run,
            ),
            timeout=settings.app_request_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROCESSING_TIMEOUT",
                "message": "The vector indexing operation timed out.",
            },
        ) from exc
    except IndexingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc


@router.post(
    "/ingestion",
    response_model=IngestionResult,
)
async def ingest_document(
    request: IngestionRequest,
    file: UploadFile = File(...),
    identity: AuthenticatedInternalContext = Depends(
        require_internal_scope("knowledge:file:read")
    ),
) -> IngestionResult:
    del identity

    try:
        content = await file.read(
            settings.extraction_max_file_size_bytes + 1
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "INVALID_DOCUMENT",
                "message": "The document could not be read.",
            },
        ) from exc
    finally:
        await file.close()

    if len(content) > settings.extraction_max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "code": "INPUT_TOO_LARGE",
                "message": "The document exceeds the configured extraction limit.",
            },
        )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                ingestion_service.process,
                document_id=request.document_id,
                document_version_id=request.document_version_id,
                document_format=request.document_format,
                content=content,
                pipeline_version=request.pipeline_version,
                processing_configuration=request.processing_configuration,
            ),
            timeout=settings.extraction_processing_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROCESSING_TIMEOUT",
                "message": "The document processing timed out.",
            },
        ) from exc
    except IngestionError as exc:
        status_code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if exc.code == "CHUNK_LIMIT_EXCEEDED"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc


@router.post(
    "/chunking",
    response_model=ChunkingResult,
)
async def chunk_document(
    normalized: NormalizationResult,
    identity: AuthenticatedInternalContext = Depends(
        require_internal_scope("knowledge:file:read")
    ),
) -> ChunkingResult:
    del identity

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                chunking_service.chunk,
                normalized,
            ),
            timeout=settings.extraction_processing_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROCESSING_TIMEOUT",
                "message": "The chunking operation timed out.",
            },
        ) from exc
    except ChunkingError as exc:
        status_code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if exc.code == "CHUNK_LIMIT_EXCEEDED"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc
    except ExtractionError as exc:
        status_code = (
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
            if exc.code == "UNSUPPORTED_FORMAT"
            else (
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
                if exc.code == "INPUT_TOO_LARGE"
                else status.HTTP_422_UNPROCESSABLE_ENTITY
            )
        )
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "INVALID_DOCUMENT",
                "message": "The document identifiers are invalid.",
            },
        ) from exc


@router.post(
    "/normalization",
    response_model=NormalizationResult,
)
async def normalize_document(
    extraction: ExtractionResult,
    identity: AuthenticatedInternalContext = Depends(
        require_internal_scope("knowledge:file:read")
    ),
) -> NormalizationResult:
    del identity

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                normalization_service.normalize,
                extraction,
            ),
            timeout=settings.extraction_processing_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "PROCESSING_TIMEOUT",
                "message": "The normalization timed out.",
            },
        ) from exc
    except NormalizationError as exc:
        status_code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if exc.code == "NORMALIZATION_LIMIT_EXCEEDED"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(
            status_code=status_code,
            detail={
                "code": exc.code,
                "message": exc.safe_message,
            },
        ) from exc
