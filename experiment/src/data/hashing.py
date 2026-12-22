"""Deterministic SHA256 digests for files, prompts and manifest records.

All hashing here is deterministic and independent of dict ordering: JSON is dumped
with ``sort_keys=True`` and a compact separator, then UTF-8 encoded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def sha256_bytes(data: bytes) -> str:
    """Hex SHA256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hex SHA256 of a file, streamed in ``chunk_size`` chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON string: sorted keys, compact separators, ``ensure_ascii``.

    ``ensure_ascii=True`` keeps the byte stream stable regardless of the machine
    locale; medical answers may contain non-ASCII characters and we do not want
    the hash to depend on how they are encoded on disk.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_obj(obj: Any) -> str:
    """Hex SHA256 of the canonical JSON encoding of ``obj``."""
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_jsonl_records(records: Iterable[dict]) -> str:
    """Order-sensitive hash of a sequence of JSONL records.

    Manifest ordering is a frozen invariant (the epoch batch plan depends on it),
    so the hash is intentionally order-sensitive: each record is canonicalised and
    joined by ``\\n`` before hashing.
    """
    payload = "\n".join(canonical_json(r) for r in records)
    return sha256_bytes(payload.encode("utf-8"))
