"""Persistent CKKS context so stored ciphertexts stay usable across restarts."""

from __future__ import annotations

import base64
import json
import os
import secrets
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.exceptions import InvalidTag

from hp_rag.core.exceptions import ConfigurationError
from hp_rag.key_management.master_keys import MasterKeyProvider
from hp_rag.security.homomorphic.tenseal_provider import TenSEALCKKSProvider


class CKKSContextStore:
    """Keeps the CKKS secret context on disk only in AES-GCM-wrapped form.

    The wrapping key is derived with HKDF from the KMA master key, so the
    secret context is as protected as every other data key in the system.
    """

    _schema_version = 1
    _info = b"hp-rag:ckks-secret-context:v1"

    def __init__(self, path: Path, master_keys: MasterKeyProvider) -> None:
        self._path = path
        self._master_keys = master_keys

    def load_or_create(self, dimension: int) -> TenSEALCKKSProvider:
        if self._path.exists():
            return self._load(dimension)
        provider = TenSEALCKKSProvider(dimension)
        self._write(dimension, provider.secret_context_bytes())
        return provider

    def _load(self, dimension: int) -> TenSEALCKKSProvider:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != self._schema_version:
                raise ValueError("unsupported schema")
            if int(payload["dimension"]) != dimension:
                raise ConfigurationError("Stored CKKS context dimension does not match HP_RAG_EMBEDDING_DIMENSION; rebuild the encrypted vector index.")
            nonce = base64.b64decode(payload["nonce"])
            ciphertext = base64.b64decode(payload["ciphertext"])
            serialized = AESGCM(self._wrapping_key(int(payload["master_key_version"]))).decrypt(nonce, ciphertext, self._aad(dimension))
        except ConfigurationError:
            raise
        except (OSError, ValueError, KeyError, TypeError, InvalidTag) as exc:
            raise ConfigurationError("Stored CKKS context is unreadable or was not wrapped by this master key.") from exc
        return TenSEALCKKSProvider.from_secret_context(dimension, serialized)

    def _write(self, dimension: int, serialized: bytes) -> None:
        version, _ = self._master_keys.current_key()
        nonce = secrets.token_bytes(12)
        ciphertext = AESGCM(self._wrapping_key(version)).encrypt(nonce, serialized, self._aad(dimension))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "schema_version": self._schema_version, "dimension": dimension, "master_key_version": version,
            "nonce": base64.b64encode(nonce).decode("ascii"), "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }), encoding="utf-8")
        os.replace(temporary, self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def _wrapping_key(self, version: int) -> bytes:
        current_version, material = self._master_keys.current_key()
        if version != current_version:
            raise ConfigurationError("Stored CKKS context was wrapped by a different master-key version.")
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=self._info).derive(material)

    @staticmethod
    def _aad(dimension: int) -> bytes:
        return f"hp-rag:ckks-context:{dimension}".encode("utf-8")
