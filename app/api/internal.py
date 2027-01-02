from __future__ import annotations

import asyncio
import hmac
import logging

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from app.core.config import settings
from app.core.execution_deadline import (
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
)
from app.schemas.authorization import IndexExecutionCredentials
from app.schemas.chunking import ChunkingResult
from app.schemas.extraction import ExtractionResult
from app.schemas.ingestion import IngestionRequest, IngestionResult
from app.schemas.indexing import (
    IndexExecutionErrorResponse,
    IndexExecutionResponse,
)
from app.schemas.normalization import NormalizationResult
from app.security.internal_auth import (
    AuthenticationUnavailableError,
    AuthenticatedInternalContext,
    OPERATION_AUDIENCES,
    authenticator,
    internal_identity_dependency,
    require_internal_scope,
)
from app.services.embedding.embedding_service import EmbeddingService
from app.services.embedding.exceptions import (
    EmbeddingProviderError,
)
from app.services.extraction.exceptions import (
    EncryptedPdfError,
    ExtractionError,
)
from app.services.extraction.extraction_service import ExtractionService
from app.services.file_transfer.private_file_client import (
    PrivateFileClient,
    PrivateFileDownloadError,
)
from app.services.generation_authorization.client import (
    GenerationAuthorizationClient,
    GenerationAuthorizationError,
)
from app.services.normalization.exceptions import NormalizationError
from app.services.normalization.normalization_service import NormalizationService
from app.services.chunking.chunking_service import ChunkingService
from app.services.chunking.exceptions import ChunkingError
from app.services.ingestion.exceptions import IngestionError
from app.services.ingestion.ingestion_service import IngestionService
from app.services.indexing.authorization import (
    validate_execution_credentials,
)
from app.services.indexing.exceptions import (
    IndexingProviderError,
)
from app.services.indexing.execution_lifecycle import (
    ExecutionLifecycleCallbackClient,
    ExecutionLifecycleCallbackError,
)
from app.services.indexing.indexing_service import VectorIndexingService
from app.services.indexing.orchestration import (
    IndexingAuthorizationOrchestrator,
)
from app.services.indexing.result_submission import (
    IndexingResultSubmissionError,
)
from app.services.qdrant.client import MediAssistQdrantClient
from app.services.qdrant.exceptions import (
    QdrantConnectionError,
)

logger = logging.getLogger(__name__)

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
generation_authorization_client = GenerationAuthorizationClient(
    settings.mediassist_php_base_url,
    settings.mediassist_php_request_timeout_seconds,
    settings.mediassist_php_tls_verify,
)
private_file_client = PrivateFileClient(
    settings.mediassist_php_base_url,
    settings.mediassist_php_request_timeout_seconds,
    settings.extraction_max_file_size_bytes,
    settings.mediassist_php_tls_verify,
)
embedding_service = EmbeddingService.from_gemini_config(settings)
indexing_orchestrator = IndexingAuthorizationOrchestrator(
    settings,
    generation_authorization_client,
    private_file_client,
    embedding_service,
    indexing_service,
    ingestion_service,
    settings.mediassist_php_base_url,
    settings.mediassist_php_request_timeout_seconds,
    settings.mediassist_php_tls_verify,
)


def _safe_execution_ids(body: object) -> tuple[str | None, str | None]:
    if not isinstance(body, dict):
        return None, None
    operation = body.get("request")
    if not isinstance(operation, dict):
        return None, None

    identifiers: list[str | None] = []
    for field in ("operation_id", "correlation_id"):
        value = operation.get(field)
        identifiers.append(
            value
            if isinstance(value, str)
            and value
            and len(value) <= 128
            and value.strip() == value
            else None
        )
    return identifiers[0], identifiers[1]


def _execution_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    outcome: str,
    operation_id: str | None,
    correlation_id: str | None,
) -> JSONResponse:
    response = IndexExecutionErrorResponse(
        error={"code": code, "message": message},
        data={
            "outcome": outcome,
            "operation_id": operation_id,
            "correlation_id": correlation_id,
        },
    )
    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(mode="json"),
    )


class SafeExecutionRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def safe_handler(request: Request):
            try:
                return await original_handler(request)
            except RequestValidationError as exc:
                operation_id, correlation_id = _safe_execution_ids(
                    exc.body
                )
                logger.warning(
                    "Index execution request rejected",
                    extra={
                        "operation_id": operation_id,
                        "correlation_id": correlation_id,
                        "outcome": "request_rejected",
                        "error_code": "INVALID_EXECUTION_REQUEST",
                    },
                )
                return _execution_error_response(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    code="INVALID_EXECUTION_REQUEST",
                    message="The indexing execution request is invalid.",
                    outcome="request_rejected",
                    operation_id=operation_id,
                    correlation_id=correlation_id,
                )

        return safe_handler


execution_router = APIRouter(route_class=SafeExecutionRoute)


def _has_transport_error(exception: Exception) -> bool:
    current: BaseException | None = exception
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(
            current,
            (
                httpx.HTTPError,
                TimeoutError,
                ConnectionError,
            ),
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _execution_failure(
    exception: Exception,
) -> tuple[int, str, str, str]:
    if isinstance(exception, ExecutionLifecycleCallbackError):
        if exception.outcome == "rejected":
            return (
                status.HTTP_409_CONFLICT,
                "LIFECYCLE_CALLBACK_REJECTED",
                "PHP rejected the execution lifecycle callback.",
                "authorization_rejected",
            )
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "OUTCOME_UNKNOWN",
            "The execution lifecycle callback outcome is uncertain.",
            "outcome_unknown",
        )

    if isinstance(exception, IndexingResultSubmissionError):
        if exception.code == "RESULT_SUBMISSION_AUTHORIZATION_REJECTED":
            return (
                status.HTTP_403_FORBIDDEN,
                "AUTHORIZATION_REJECTED",
                "PHP rejected the indexing result authorization.",
                "authorization_rejected",
            )
        if exception.code == "RESULT_SUBMISSION_REJECTED":
            return (
                status.HTTP_502_BAD_GATEWAY,
                "RESULT_SUBMISSION_REJECTED",
                "PHP did not accept the indexing result.",
                "execution_error",
            )
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "OUTCOME_UNKNOWN",
            "The indexing result acceptance could not be confirmed.",
            "outcome_unknown",
        )

    if isinstance(exception, GenerationAuthorizationError):
        if exception.code == "AUTHORIZATION_UNAVAILABLE":
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "OUTCOME_UNKNOWN",
                "The downstream authorization outcome is uncertain.",
                "outcome_unknown",
            )
        if exception.code in {
            "AUTHORIZATION_FAILED",
            "AUTHORIZATION_CONTEXT_MISMATCH",
            "AUTHORIZATION_EXPIRED",
        }:
            return (
                status.HTTP_403_FORBIDDEN,
                "AUTHORIZATION_REJECTED",
                "PHP rejected the generation authorization request.",
                "authorization_rejected",
            )
        return (
            status.HTTP_502_BAD_GATEWAY,
            "AUTHORIZATION_RESPONSE_INVALID",
            "PHP returned an invalid generation authorization response.",
            "execution_error",
        )

    if isinstance(exception, PrivateFileDownloadError):
        if exception.code == "FILE_READ_REJECTED":
            return (
                status.HTTP_403_FORBIDDEN,
                "AUTHORIZATION_REJECTED",
                "PHP rejected the private-file authorization.",
                "authorization_rejected",
            )
        if exception.code == "FILE_TRANSFER_FAILED":
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "OUTCOME_UNKNOWN",
                "The private-file transfer outcome is uncertain.",
                "outcome_unknown",
            )

    if isinstance(
        exception,
        (
            EmbeddingProviderError,
            IndexingProviderError,
            QdrantConnectionError,
            ExecutionDeadlineExceeded,
        ),
    ) or _has_transport_error(exception):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "OUTCOME_UNKNOWN",
            "The indexing outcome is uncertain; retain this operation identity.",
            "outcome_unknown",
        )

    return (
        status.HTTP_502_BAD_GATEWAY,
        "INDEXING_EXECUTION_FAILED",
        "The indexing execution failed before acceptance was confirmed.",
        "execution_error",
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


@execution_router.post(
    "/knowledge/indexing/execute",
    response_model=IndexExecutionResponse,
    responses={
        401: {"model": IndexExecutionErrorResponse},
        403: {"model": IndexExecutionErrorResponse},
        422: {"model": IndexExecutionErrorResponse},
        502: {"model": IndexExecutionErrorResponse},
        503: {"model": IndexExecutionErrorResponse},
    },
)
def execute_indexing(
    execution: IndexExecutionCredentials,
    authorization: str | None = Header(default=None),
) -> IndexExecutionResponse | JSONResponse:
    request = execution.request
    operation_id = request.operation_id
    correlation_id = request.correlation_id

    try:
        identity = authenticator.authenticate(authorization or "")
    except AuthenticationUnavailableError:
        logger.error(
            "Index execution authentication unavailable",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "execution_error",
                "error_code": "AUTHENTICATION_UNAVAILABLE",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="AUTHENTICATION_UNAVAILABLE",
            message="Internal delegated authentication is unavailable.",
            outcome="execution_error",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )
    except HTTPException:
        logger.warning(
            "Index execution authentication rejected",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "authorization_rejected",
                "error_code": "INVALID_INTERNAL_CREDENTIALS",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_INTERNAL_CREDENTIALS",
            message="Valid delegated execution credentials are required.",
            outcome="authorization_rejected",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )

    if (
        identity.scopes != ("knowledge:index:execute",)
        or identity.audience
        != OPERATION_AUDIENCES["knowledge:index:execute"]
        or identity.operation_id != operation_id
    ):
        logger.warning(
            "Index execution authorization rejected",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "authorization_rejected",
                "error_code": "EXECUTION_TOKEN_BINDING_REJECTED",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_403_FORBIDDEN,
            code="EXECUTION_TOKEN_BINDING_REJECTED",
            message="The delegated token is not authorized for this operation.",
            outcome="authorization_rejected",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )

    bearer_token = (authorization or "").partition(" ")[2]
    bundled_execution_token = (
        execution.credentials.tokens["index_execute"].get_secret_value()
    )
    if not hmac.compare_digest(bearer_token, bundled_execution_token):
        logger.warning(
            "Index execution credential binding rejected",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "authorization_rejected",
                "error_code": "EXECUTION_TOKEN_BINDING_REJECTED",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_403_FORBIDDEN,
            code="EXECUTION_TOKEN_BINDING_REJECTED",
            message="The request token does not match the credential bundle.",
            outcome="authorization_rejected",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )

    try:
        authorized_credentials = validate_execution_credentials(
            execution,
            token_authenticator=authenticator,
        )
    except AuthenticationUnavailableError:
        logger.error(
            "Index execution credential verification unavailable",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "execution_error",
                "error_code": "AUTHENTICATION_UNAVAILABLE",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="AUTHENTICATION_UNAVAILABLE",
            message="Internal delegated authentication is unavailable.",
            outcome="execution_error",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )
    except HTTPException:
        logger.warning(
            "Index execution credential rejected",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "authorization_rejected",
                "error_code": "INVALID_DELEGATED_CREDENTIALS",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="INVALID_DELEGATED_CREDENTIALS",
            message="The delegated credential bundle is invalid.",
            outcome="authorization_rejected",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )
    except ValueError:
        logger.warning(
            "Index execution credential binding rejected",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": "authorization_rejected",
                "error_code": "DELEGATED_CREDENTIAL_BINDING_REJECTED",
            },
        )
        return _execution_error_response(
            status_code=status.HTTP_403_FORBIDDEN,
            code="DELEGATED_CREDENTIAL_BINDING_REJECTED",
            message="The delegated credentials do not authorize this operation.",
            outcome="authorization_rejected",
            operation_id=operation_id,
            correlation_id=correlation_id,
        )

    lifecycle_client: ExecutionLifecycleCallbackClient | None = None
    deadline: ExecutionDeadline | None = None
    try:
        lifecycle_identity = {
            "execution_attempt_uuid": (
                authorized_credentials.execution_attempt_uuid
            ),
            "operation_id": operation_id,
            "correlation_id": correlation_id,
            "organization_id": request.organization_id,
            **authorized_credentials.claim_context.model_dump(),
        }
        lifecycle_client = ExecutionLifecycleCallbackClient(
            settings.mediassist_php_base_url,
            settings.mediassist_php_request_timeout_seconds,
            settings.mediassist_php_tls_verify,
            delegated_token=authorized_credentials.tokens[
                "execution_lifecycle"
            ],
            identity=lifecycle_identity,
        )
        deadline = ExecutionDeadline(
            settings.rag_ai_execution_timeout_seconds,
            settings.mediassist_php_request_timeout_seconds,
            settings.rag_ai_execution_safety_margin_seconds,
        )
        lifecycle_client.start(
            timeout_seconds=deadline.timeout_for_operation(
                settings.mediassist_php_request_timeout_seconds
            )
        )
        result = indexing_orchestrator.execute(
            request,
            authorized_credentials,
            settings.temporary_directory,
            deadline,
            lifecycle_client,
        )
    except Exception as exc:
        status_code, code, message, outcome = _execution_failure(exc)
        if (
            lifecycle_client is not None
            and not isinstance(exc, ExecutionLifecycleCallbackError)
            and outcome != "outcome_unknown"
        ):
            failure_classification = {
                "AUTHORIZATION_REJECTED": "AUTHORIZATION_REJECTED",
                "EXECUTION_DEADLINE_EXCEEDED": (
                    "EXECUTION_DEADLINE_EXCEEDED"
                ),
                "RESULT_SUBMISSION_REJECTED": (
                    "RESULT_SUBMISSION_REJECTED"
                ),
            }.get(code, "INDEXING_EXECUTION_FAILED")
            failure_timeout = None
            if deadline is not None:
                try:
                    failure_timeout = deadline.timeout_for_result_submission(
                        settings.mediassist_php_request_timeout_seconds
                    )
                except ExecutionDeadlineExceeded:
                    pass
            if failure_timeout is not None:
                try:
                    lifecycle_client.failure(
                        failure_classification,
                        timeout_seconds=failure_timeout,
                    )
                except ExecutionLifecycleCallbackError as callback_error:
                    status_code, code, message, outcome = _execution_failure(
                        callback_error
                    )
        logger.warning(
            "Index execution did not confirm acceptance",
            extra={
                "operation_id": operation_id,
                "correlation_id": correlation_id,
                "outcome": outcome,
                "error_code": code,
            },
        )
        return _execution_error_response(
            status_code=status_code,
            code=code,
            message=message,
            outcome=outcome,
            operation_id=operation_id,
            correlation_id=correlation_id,
        )

    outcome = (
        "completed"
        if result.overall_status == "completed"
        else "failure_accepted"
    )
    logger.info(
        "Index execution result accepted by PHP",
        extra={
            "operation_id": operation_id,
            "correlation_id": correlation_id,
            "outcome": outcome,
        },
    )
    return IndexExecutionResponse(
        data={
            "contract_version": "5f-p6e-a-v1",
            "outcome": outcome,
            "operation_id": operation_id,
            "correlation_id": correlation_id,
            "result_status": result.overall_status,
        },
    )


router.include_router(execution_router)
