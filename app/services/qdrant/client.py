from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import TypeVar

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models

from app.core.config import Settings
from app.schemas.qdrant import QdrantCollectionConfig, QdrantPayloadSchema
from app.services.qdrant.exceptions import (
    QdrantCollectionIncompatibleError,
    QdrantConfigurationError,
    QdrantConnectionError,
)
from app.services.qdrant.naming import generate_collection_name

T = TypeVar("T")


class MediAssistQdrantClient:
    def __init__(self, config: Settings):
        self.config = config
        self.url = config.qdrant_url
        self.timeout = config.qdrant_timeout_seconds

        if not self.url:
            raise QdrantConfigurationError()

        self.client = QdrantClient(
            url=self.url,
            api_key=config.qdrant_api_key or None,
            timeout=self.timeout,
            https=self.url.startswith("https://"),
            verify=config.qdrant_tls_verify,
        )

    def check_connection(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def collection_exists(
        self,
        collection_name: str,
        timeout_seconds: float | None = None,
    ) -> bool:
        try:
            if timeout_seconds is not None:
                return self._run_async_operation(
                    lambda client, timeout: client.collection_exists(
                        collection_name,
                        timeout=timeout,
                    ),
                    timeout_seconds,
                )
            return self.client.collection_exists(collection_name)
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def require_authorized_collection(
        self,
        authorized_collection_name: str,
        requested_collection_name: str,
    ) -> str:
        if (
            requested_collection_name
            != authorized_collection_name
        ):
            raise QdrantConfigurationError()

        return authorized_collection_name

    def get_collection_config(
        self,
        collection_name: str,
        timeout_seconds: float | None = None,
    ) -> models.CollectionInfo:
        try:
            if timeout_seconds is not None:
                return self._run_async_operation(
                    lambda client, timeout: client.get_collection(
                        collection_name,
                        timeout=timeout,
                    ),
                    timeout_seconds,
                )
            return self.client.get_collection(collection_name)
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def upsert(
        self,
        *,
        collection_name: str,
        points: list[models.PointStruct],
        wait: bool = True,
        timeout_seconds: float | None = None,
    ) -> models.UpdateResult:
        try:
            if timeout_seconds is not None:
                return self._run_async_operation(
                    lambda client, timeout: client.upsert(
                        collection_name=collection_name,
                        points=points,
                        wait=wait,
                        timeout=timeout,
                    ),
                    timeout_seconds,
                )
            return self.client.upsert(
                collection_name=collection_name,
                points=points,
                wait=wait,
            )
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def retrieve(
        self,
        *,
        collection_name: str,
        ids: list[str],
        with_payload: bool = True,
        with_vectors: bool = False,
        timeout_seconds: float | None = None,
    ) -> list[models.Record]:
        try:
            if timeout_seconds is not None:
                return self._run_async_operation(
                    lambda client, timeout: client.retrieve(
                        collection_name=collection_name,
                        ids=ids,
                        with_payload=with_payload,
                        with_vectors=with_vectors,
                        timeout=timeout,
                    ),
                    timeout_seconds,
                )
            return self.client.retrieve(
                collection_name=collection_name,
                ids=ids,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def _run_async_operation(
        self,
        operation: Callable[
            [AsyncQdrantClient, int],
            Awaitable[T],
        ],
        timeout_seconds: float,
    ) -> T:
        if not math.isfinite(timeout_seconds) or timeout_seconds < 1:
            raise QdrantConfigurationError()

        transport_timeout = math.ceil(timeout_seconds)
        server_timeout = math.floor(timeout_seconds)

        async def execute() -> T:
            client = AsyncQdrantClient(
                url=self.url,
                api_key=self.config.qdrant_api_key or None,
                timeout=transport_timeout,
                https=self.url.startswith("https://"),
                verify=self.config.qdrant_tls_verify,
                check_compatibility=False,
            )
            try:
                return await asyncio.wait_for(
                    operation(client, server_timeout),
                    timeout=timeout_seconds,
                )
            finally:
                await client.close()

        return asyncio.run(execute())

    def create_collection(
        self,
        collection_config: QdrantCollectionConfig,
    ) -> bool:
        if self.collection_exists(collection_config.collection_name):
            return False

        try:
            self.client.create_collection(
                collection_name=collection_config.collection_name,
                vectors_config=models.VectorParams(
                    size=collection_config.embedding_dimensions,
                    distance=models.Distance.COSINE,
                ),
            )
            self._initialize_payload_indexes(
                collection_config.collection_name
            )
            return True
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def initialize_collection(
        self,
        collection_config: QdrantCollectionConfig,
    ) -> dict:
        if not self._is_valid_collection_name(
            collection_config.collection_name
        ):
            raise QdrantConfigurationError()

        if self.collection_exists(collection_config.collection_name):
            self.verify_compatibility(collection_config)
            self._initialize_payload_indexes(
                collection_config.collection_name
            )
            return {
                "created": False,
                "ready": True,
            }

        created = self.create_collection(collection_config)
        return {
            "created": created,
            "ready": True,
        }

    def verify_compatibility(
        self,
        collection_config: QdrantCollectionConfig,
        timeout_seconds: float | None = None,
    ) -> None:
        try:
            info = self.get_collection_config(
                collection_config.collection_name,
                timeout_seconds=timeout_seconds,
            )
            vectors = info.config.params.vectors
            if isinstance(vectors, models.VectorParams):
                size = vectors.size
                distance = vectors.distance
            else:
                raise QdrantCollectionIncompatibleError()

            if (
                size != collection_config.embedding_dimensions
                or distance != models.Distance.COSINE
            ):
                raise QdrantCollectionIncompatibleError()
        except QdrantCollectionIncompatibleError:
            raise
        except Exception as exc:
            raise QdrantConnectionError() from exc

    def _initialize_payload_indexes(
        self,
        collection_name: str,
    ) -> None:
        indexes = [
            ("tenant_id", models.PayloadSchemaType.KEYWORD),
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("document_version_id", models.PayloadSchemaType.KEYWORD),
            ("index_generation_id", models.PayloadSchemaType.KEYWORD),
            ("chunk_sequence", models.PayloadSchemaType.INTEGER),
        ]

        try:
            for field_name, field_type in indexes:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
        except Exception as exc:
            raise QdrantConnectionError() from exc

    @staticmethod
    def _is_valid_collection_name(name: str) -> bool:
        return len(name) <= 255 and all(
            character.isalnum()
            or character in {"_", "-"}
            for character in name
        )

    @staticmethod
    def build_collection_config(
        tenant_id: str,
        index_generation_id: str,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        embedding_configuration_fingerprint: str,
    ) -> QdrantCollectionConfig:
        collection_name = generate_collection_name(
            tenant_id,
            index_generation_id,
        )
        return QdrantCollectionConfig(
            tenant_id=tenant_id,
            index_generation_id=index_generation_id,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            distance_metric="COSINE",
            embedding_configuration_fingerprint=embedding_configuration_fingerprint,
        )

    @staticmethod
    def build_payload(
        payload: QdrantPayloadSchema,
    ) -> dict:
        return payload.model_dump(mode="json")
