"""Persistent index of CKKS-encrypted DP vectors (the "Encrypted Vector Index")."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from typing import Mapping, Sequence

from hp_rag.core.exceptions import ConfigurationError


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
        self._memory: dict[str, bytes] = {}
        if directory is not None:
            self._entries = self._load_manifest()

    def insert(self, chunk_id: str, vector_id: str, values: Sequence[float]) -> None:
        ciphertext = self._encryptor.encrypt_serialized(values)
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
            self._write_manifest()

    def delete(self, chunk_id: str) -> bool:
        with self._lock:
            if chunk_id not in self._entries:
                return False
            del self._entries[chunk_id]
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

    def _load_manifest(self) -> dict[str, str]:
        path = self._manifest_path()
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                raise ValueError("manifest must map chunk IDs to vector IDs")
            return dict(value)
        except (OSError, ValueError) as exc:
            raise ConfigurationError("Encrypted vector index manifest could not be read safely.") from exc

    def _write_manifest(self) -> None:
        if self._directory is None:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._manifest_path()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._entries, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)


def synchronize_encrypted_index(index, encrypted_index: CKKSEncryptedVectorIndex, chunk_ids: Sequence[str] | None = None) -> int:
    """Make the encrypted index mirror FAISS for the given (or all) chunks.

    Missing or stale ciphertexts are (re)encrypted from the DP vector FAISS
    holds; ciphertexts for chunks FAISS no longer holds are removed. Returns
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
