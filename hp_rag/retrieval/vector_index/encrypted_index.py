"""Persistent index of CKKS-encrypted DP vectors (the "Encrypted Vector Index")."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from threading import RLock
from typing import Mapping, Sequence

from hp_rag.core.exceptions import ConfigurationError


EXACT = "exact"  # CKKS encryption of the exact (unit-normalized) embedding
DP_MIRROR = "dp"  # legacy: CKKS encryption of the DP vector FAISS holds
DP_HE = "dp_he"  # series design: CKKS encryption of a light-DP release (own epsilon)
SCORED_WITH_EXACT_QUERY = frozenset({EXACT, DP_HE})


def unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    """L2-normalize so encrypted dot products are cosine similarities."""
    norm = math.sqrt(sum(float(value) * float(value) for value in values))
    if norm == 0 or not math.isfinite(norm):
        return tuple(float(value) for value in values)
    return tuple(float(value) / norm for value in values)


class CKKSEncryptedVectorIndex:
    """Stores one CKKS ciphertext per indexed chunk, keyed by chunk ID.

    Each ciphertext encrypts the same DP-protected vector that FAISS holds,
    so encrypted similarity can be computed against stored ciphertexts
    without re-reading or re-encrypting plaintext vectors at query time.
    With a directory, ciphertexts are written as one file per chunk plus a
    small JSON manifest; without one the index is memory-only (tests).
    Nothing here can decrypt: it is given the public-key CKKS scorer only,
    and the secret key stays with the key holder.
    """

    def __init__(self, encryptor, directory: Path | None = None) -> None:
        self._encryptor = encryptor
        self._directory = directory
        self._lock = RLock()
        self._entries: dict[str, str] = {}  # chunk_id -> vector_id
        self._sources: dict[str, str] = {}  # chunk_id -> EXACT | DP_MIRROR
        self._memory: dict[str, bytes] = {}
        if directory is not None:
            self._entries, self._sources = self._load_manifest()

    def insert(self, chunk_id: str, vector_id: str, values: Sequence[float], source: str = DP_MIRROR) -> None:
        if source not in {EXACT, DP_MIRROR, DP_HE}:
            raise ConfigurationError("Unknown encrypted vector source.")
        # EXACT and DP_HE vectors are unit-normalized (post-processing for
        # DP_HE) so encrypted dot products are cosine similarities.
        ciphertext = self._encryptor.encrypt_serialized(unit_vector(values) if source in SCORED_WITH_EXACT_QUERY else values)
        with self._lock:
            if self._directory is None:
                self._memory[chunk_id] = ciphertext
            else:
                self._directory.mkdir(parents=True, exist_ok=True)
                path = self._file(chunk_id)
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(ciphertext)
                os.replace(temporary, path)
            self._entries[chunk_id] = vector_id
            self._sources[chunk_id] = source
            self._write_manifest()

    def delete(self, chunk_id: str) -> bool:
        with self._lock:
            if chunk_id not in self._entries:
                return False
            del self._entries[chunk_id]
            self._sources.pop(chunk_id, None)
            self._memory.pop(chunk_id, None)
            self._write_manifest()
            if self._directory is not None:
                try:
                    self._file(chunk_id).unlink()
                except FileNotFoundError:
                    pass
            return True

    def vector_id_for(self, chunk_id: str) -> str | None:
        with self._lock:
            return self._entries.get(chunk_id)

    def source_for(self, chunk_id: str) -> str | None:
        with self._lock:
            return self._sources.get(chunk_id)

    def legacy_count(self) -> int:
        """Ciphertexts that still mirror FAISS DP vectors (fixed by a rebuild)."""
        with self._lock:
            return sum(1 for source in self._sources.values() if source == DP_MIRROR)

    def source_counts(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for source in self._sources.values():
                counts[source] = counts.get(source, 0) + 1
            return counts

    def indexed_chunk_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._entries)

    def ciphertexts(self, chunk_ids: Sequence[str]) -> Mapping[str, bytes]:
        """Return stored ciphertexts; a missing one is an integrity failure."""
        result: dict[str, bytes] = {}
        with self._lock:
            for chunk_id in chunk_ids:
                if chunk_id not in self._entries:
                    raise ConfigurationError("Encrypted vector index is missing a ciphertext for an indexed chunk.")
                if self._directory is None:
                    result[chunk_id] = self._memory[chunk_id]
                else:
                    try:
                        result[chunk_id] = self._file(chunk_id).read_bytes()
                    except OSError as exc:
                        raise ConfigurationError("Encrypted vector index file is missing or unreadable.") from exc
        return result

    def _file(self, chunk_id: str) -> Path:
        assert self._directory is not None
        return self._directory / (hashlib.sha256(chunk_id.encode("utf-8")).hexdigest() + ".ckks")

    def _manifest_path(self) -> Path:
        assert self._directory is not None
        return self._directory / "manifest.json"

    def _load_manifest(self) -> tuple[dict[str, str], dict[str, str]]:
        path = self._manifest_path()
        if not path.exists():
            return {}, {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("manifest must be an object")
            if value.get("schema_version") == 2:
                entries, sources = {}, {}
                for chunk_id, item in value["entries"].items():
                    if not isinstance(item, dict) or not isinstance(item.get("vector_id"), str) or item.get("source") not in {EXACT, DP_MIRROR, DP_HE}:
                        raise ValueError("invalid manifest entry")
                    entries[chunk_id], sources[chunk_id] = item["vector_id"], item["source"]
                return entries, sources
            # Schema 1: chunk_id -> vector_id, all mirrors of DP vectors.
            if any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                raise ValueError("manifest must map chunk IDs to vector IDs")
            return dict(value), {chunk_id: DP_MIRROR for chunk_id in value}
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            raise ConfigurationError("Encrypted vector index manifest could not be read safely.") from exc

    def _write_manifest(self) -> None:
        if self._directory is None:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._manifest_path()
        temporary = path.with_suffix(".tmp")
        entries = {chunk_id: {"vector_id": vector_id, "source": self._sources.get(chunk_id, DP_MIRROR)} for chunk_id, vector_id in self._entries.items()}
        temporary.write_text(json.dumps({"schema_version": 2, "entries": entries}, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)


def synchronize_encrypted_index(index, encrypted_index: CKKSEncryptedVectorIndex, chunk_ids: Sequence[str] | None = None) -> int:
    """Make the encrypted index mirror FAISS for the given (or all) chunks.

    Missing or stale ciphertexts are backfilled from the DP vector FAISS
    holds (a legacy ``DP_MIRROR`` entry; ingestion writes ``EXACT`` ones); ciphertexts for chunks FAISS no longer holds are removed. Returns
    the number of ciphertexts written.
    """
    written = 0
    targets = tuple(index.indexed_chunk_ids()) if chunk_ids is None else tuple(chunk_ids)
    for chunk_id in targets:
        metadata = index.metadata_for(chunk_id)
        if metadata is None:
            encrypted_index.delete(chunk_id)
            continue
        if encrypted_index.vector_id_for(chunk_id) != metadata.vector_id:
            encrypted_index.insert(chunk_id, metadata.vector_id, index.stored_vector(chunk_id))
            written += 1
    if chunk_ids is None:
        live = set(targets)
        for chunk_id in encrypted_index.indexed_chunk_ids():
            if chunk_id not in live:
                encrypted_index.delete(chunk_id)
    return written
