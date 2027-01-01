from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.config import Settings
from app.schemas.qdrant import QdrantCollectionConfig, QdrantPayloadSchema
from app.services.qdrant.exceptions import (
    QdrantCollectionIncompatibleError,
    QdrantConfigurationError,
    QdrantConnectionError,
)
from app.services.qdrant.naming import generate_collection_name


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

    def collection_exists(self, collection_name: str) -> bool:
        try:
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
    ) -> models.CollectionInfo:
        try:
            return self.client.get_collection(collection_name)
        except Exception as exc:
            raise QdrantConnectionError() from exc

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
    ) -> None:
        try:
            info = self.get_collection_config(
                collection_config.collection_name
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
