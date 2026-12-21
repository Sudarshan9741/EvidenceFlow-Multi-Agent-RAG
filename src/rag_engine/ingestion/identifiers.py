from __future__ import annotations

import hashlib


def stable_document_id(source: str) -> str:
    normalized = source.replace("\\", "/").strip("/").casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def stable_chunk_ref(document_id: str, content_hash: str) -> str:
    value = f"{document_id}:{content_hash}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]
