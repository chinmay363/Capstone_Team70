"""Root-key providers isolated from ordinary application configuration."""

from __future__ import annotations

import os
import secrets
from abc import ABC, abstractmethod
from pathlib import Path

from hp_rag.core.exceptions import KeyManagementError


class MasterKeyProvider(ABC):
    """Supplies root-key material exclusively to the KMA service boundary."""

    @abstractmethod
    def current_key(self) -> tuple[int, bytes]:
        """Return the active root-key version and 256-bit key material."""


class LocalFileMasterKeyProvider(MasterKeyProvider):
    """Development-only root-key provider backed by a dedicated local file.

    This provider is a local prototype boundary, not an HSM, cloud KMS, or
    production key-custody design. The file must be outside source control and
    its path is provided explicitly by trusted deployment composition.
    """

    _key_size = 32

    def __init__(self, key_path: Path, version: int = 1):
        if version < 1:
            raise ValueError("Master key version must be positive.")
        self._key_path = key_path
        self._version = version

    def current_key(self) -> tuple[int, bytes]:
        self._key_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            material = self._key_path.read_bytes()
        except FileNotFoundError:
            material = self._create_key_file()
        if len(material) != self._key_size:
            raise KeyManagementError("Local master-key file has an invalid size.")
        return self._version, material

    def _create_key_file(self) -> bytes:
        material = secrets.token_bytes(self._key_size)
        try:
            descriptor = os.open(
                self._key_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            return self._key_path.read_bytes()
        try:
            with os.fdopen(descriptor, "wb") as key_file:
                key_file.write(material)
        except Exception:
            try:
                self._key_path.unlink(missing_ok=True)
            finally:
                raise
        try:
            os.chmod(self._key_path, 0o600)
        except OSError:
            # Windows ACL management is deployment-specific. The limitation is
            # documented rather than represented as equivalent POSIX behavior.
            pass
        return material
