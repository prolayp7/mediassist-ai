from __future__ import annotations

import re
import hashlib


COLLECTION_PREFIX = "mediassist_knowledge"
VALID_NAME = re.compile(r"\A[a-zA-Z0-9_-]{1,255}\z")


def generate_collection_name(
    tenant_id: str,
    index_generation_id: str,
) -> str:
    tenant = re.sub(r"[^a-zA-Z0-9_-]", "-", tenant_id).strip("-")
    if not tenant:
        tenant = "tenant"

    digest = hashlib.sha256(
        f"{tenant_id}:{index_generation_id}".encode("utf-8")
    ).hexdigest()[:12]
    name = f"{COLLECTION_PREFIX}_{tenant}_{digest}"

    if not VALID_NAME.fullmatch(name):
        raise ValueError("Invalid Qdrant collection name.")

    return name
