from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.parse import quote

import httpx


class PrivateFileDownloadError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.safe_message = message


class PrivateFileClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        max_file_size_bytes: int,
        verify_tls: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_file_size_bytes = max_file_size_bytes
        self.verify_tls = verify_tls

    def download(
        self,
        *,
        delegated_token: str,
        organization_id: str,
        document_id: str,
        document_version_id: str,
        expected_sha256: str,
        expected_length: int,
        operation_id: str,
        correlation_id: str,
        temporary_directory: Path,
        timeout_seconds: float | None = None,
    ) -> Path:
        del organization_id
        del operation_id
        timeout = (
            self.timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )

        temporary_directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix="mediassist-document-",
            suffix=".part",
            dir=temporary_directory,
        )
        os.chmod(temporary_name, 0o600)
        temporary_path = Path(temporary_name)
        url = (
            f"{self.base_url}/api/v1/internal/knowledge/"
            f"documents/{quote(str(document_id), safe='')}/"
            f"versions/{quote(str(document_version_id), safe='')}/file"
        )

        try:
            with os.fdopen(descriptor, "wb") as handle:
                async def download() -> None:
                    digest = hashlib.sha256()
                    actual_length = 0

                    async with httpx.AsyncClient(
                        timeout=timeout,
                        verify=self.verify_tls,
                    ) as client:
                        async with client.stream(
                            "GET",
                            url,
                            headers={
                                "Authorization": f"Bearer {delegated_token}",
                                "X-Correlation-ID": correlation_id,
                                "Accept": "application/octet-stream",
                            },
                        ) as response:
                            if response.status_code != 200:
                                raise PrivateFileDownloadError(
                                    "FILE_READ_REJECTED",
                                    "The authorized file request was rejected.",
                                )

                            response_hash = (
                                response.headers.get("X-Knowledge-SHA256")
                                or ""
                            ).lower()
                            response_length = response.headers.get(
                                "X-Knowledge-Length"
                            )

                            if (
                                len(response_hash) != 64
                                or response_length is None
                            ):
                                raise PrivateFileDownloadError(
                                    "FILE_METADATA_INVALID",
                                    "The file transfer metadata is invalid.",
                                )

                            try:
                                declared_length = int(response_length)
                            except ValueError as exc:
                                raise PrivateFileDownloadError(
                                    "FILE_METADATA_INVALID",
                                    "The file transfer metadata is invalid.",
                                ) from exc

                            if (
                                declared_length != expected_length
                                or response_hash != expected_sha256.lower()
                            ):
                                raise PrivateFileDownloadError(
                                    "FILE_IDENTITY_MISMATCH",
                                    "The file identity does not match.",
                                )

                            async for chunk in response.aiter_bytes(
                                64 * 1024
                            ):
                                actual_length += len(chunk)
                                if (
                                    actual_length
                                    > self.max_file_size_bytes
                                ):
                                    raise PrivateFileDownloadError(
                                        "FILE_TOO_LARGE",
                                        "The downloaded file exceeds limits.",
                                    )
                                digest.update(chunk)
                                handle.write(chunk)

                    actual_hash = digest.hexdigest()
                    if (
                        actual_length != expected_length
                        or actual_hash != expected_sha256.lower()
                        or response_hash != actual_hash
                    ):
                        raise PrivateFileDownloadError(
                            "FILE_VERIFICATION_FAILED",
                            "The downloaded file could not be verified.",
                        )

                    handle.flush()
                    os.fsync(handle.fileno())

                asyncio.run(
                    asyncio.wait_for(download(), timeout=timeout)
                )

            return temporary_path
        except PrivateFileDownloadError:
            temporary_path.unlink(missing_ok=True)
            raise
        except httpx.HTTPError as exc:
            temporary_path.unlink(missing_ok=True)
            raise PrivateFileDownloadError(
                "FILE_TRANSFER_FAILED",
                "The authorized file transfer failed.",
            ) from exc
        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            raise PrivateFileDownloadError(
                "FILE_TRANSFER_FAILED",
                "The authorized file transfer failed.",
            ) from exc
