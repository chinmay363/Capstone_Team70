"""Docker command provider for OpenABE ciphertext-policy envelope encryption."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import time
from pathlib import Path, PurePosixPath
from typing import Sequence

from hp_rag.core.exceptions import ConfigurationError, EncryptionError, ExternalServiceError
from hp_rag.core.protocols import AttributeBasedEncryptionProvider

_DOCKER_ATTEMPTS = 3
_DOCKER_RUN_ERROR = 125  # `docker run` itself failed (daemon, image, mount), not the command inside


class OpenABEDockerProvider(AttributeBasedEncryptionProvider):
    """Use the ``NyuB/openABE-tools`` command-tool container for CP-ABE.

    Authority master material and issued attribute keys are mounted only into the
    short-lived container at ``/authority``. The application database receives
    OpenABE ciphertexts, never authority material or plaintext DEKs.
    """

    _scheme = "CP"
    _container_authority_directory = "/authority"

    def __init__(self, openabe_image: str, authority_directory: str) -> None:
        self._openabe_image = self._validated_image(openabe_image)
        self._authority_directory = self._validated_host_directory(authority_directory)

    def setup(self) -> None:
        self._run(
            """
            set -euo pipefail
            umask 077
            mkdir -p /authority/users /authority/.work
            chmod 700 /authority /authority/users /authority/.work
            if [ ! -s /authority/authority.mpk.cpabe ] || [ ! -s /authority/authority.msk.cpabe ]; then
                cd /authority
                oabe_setup -s CP -p authority
                chmod 600 authority.msk.cpabe authority.mpk.cpabe
            fi
            """
        )

    def has_authority_material(self) -> bool:
        """Return whether the provider-local CP-ABE authority files exist."""
        result = self._run(
            """
            set -euo pipefail
            if [ -s /authority/authority.mpk.cpabe ] && [ -s /authority/authority.msk.cpabe ]; then printf 'yes'; else printf 'no'; fi
            """
        )
        return result == "yes"

    def protect_dek(self, dek: bytes, access_policy: str) -> bytes:
        if len(dek) != 32:
            raise EncryptionError("OpenABE envelope encryption requires a 32-byte DEK.")
        if not access_policy.strip():
            raise EncryptionError("A CP-ABE access policy is required for DEK protection.")
        self.setup()
        encoded_dek = base64.b64encode(dek).decode("ascii")
        output = self._run(
            """
            set -euo pipefail
            umask 077
            policy="$(printf '%s' "$1" | base64 --decode)"
            encoded_dek="$(printf '%s' "$2" | base64 --decode)"
            work="$(mktemp -d /authority/.work/protect.XXXXXX)"
            trap 'rm -rf "$work"' EXIT
            printf '%s' "$encoded_dek" | base64 --decode > "$work/dek.bin"
            oabe_enc -s CP -p /authority/authority -e "$policy" -i "$work/dek.bin" -o "$work/dek.cpabe" >/dev/null
            base64 --wrap=0 "$work/dek.cpabe"
            """,
            access_policy,
            encoded_dek,
        )
        try:
            return base64.b64decode(output, validate=True)
        except ValueError as exc:
            raise EncryptionError("OpenABE did not produce a valid DEK envelope.") from exc

    def issue_user_key(self, principal_id: str, attributes: Sequence[str]) -> str:
        if not principal_id.strip():
            raise EncryptionError("An attribute-key principal identifier is required.")
        normalized_attributes = tuple(sorted({attribute.strip() for attribute in attributes if attribute.strip()}))
        if not normalized_attributes:
            raise EncryptionError("At least one CP-ABE attribute is required.")
        self.setup()
        principal_reference = hashlib.sha256(principal_id.encode("utf-8")).hexdigest()
        attribute_list = "|".join(normalized_attributes)
        attribute_reference = hashlib.sha256(attribute_list.encode("utf-8")).hexdigest()
        output = self._run(
            """
            set -euo pipefail
            umask 077
            principal="$(printf '%s' "$1" | base64 --decode)"
            attribute_reference="$(printf '%s' "$2" | base64 --decode)"
            attributes="$(printf '%s' "$3" | base64 --decode)"
            directory="/authority/users/$principal"
            base="$directory/$attribute_reference"
            key="$base.key"
            mkdir -p "$directory"
            chmod 700 "$directory"
            if [ ! -s "$key" ]; then
                oabe_keygen -s CP -p /authority/authority -i "$attributes" -o "$base" >/dev/null
                chmod 600 "$key"
            fi
            printf '%s' "$key"
            """,
            principal_reference,
            attribute_reference,
            attribute_list,
        )
        return self._validated_container_key_reference(output)

    def recover_dek(self, protected_dek: bytes, user_key_reference: str) -> bytes:
        if not protected_dek:
            raise EncryptionError("OpenABE-protected DEK is required.")
        key_reference = self._validated_container_key_reference(user_key_reference)
        self.setup()
        encoded_envelope = base64.b64encode(protected_dek).decode("ascii")
        output = self._run(
            """
            set -euo pipefail
            umask 077
            key="$(printf '%s' "$1" | base64 --decode)"
            envelope="$(printf '%s' "$2" | base64 --decode)"
            work="$(mktemp -d /authority/.work/recover.XXXXXX)"
            trap 'rm -rf "$work"' EXIT
            printf '%s' "$envelope" | base64 --decode > "$work/dek.cpabe"
            oabe_dec -s CP -p /authority/authority -k "$key" -i "$work/dek.cpabe" -o "$work/dek.bin" >/dev/null
            base64 --wrap=0 "$work/dek.bin"
            """,
            key_reference,
            encoded_envelope,
        )
        try:
            dek = base64.b64decode(output, validate=True)
        except ValueError as exc:
            raise EncryptionError("OpenABE returned malformed recovered key material.") from exc
        if len(dek) != 32:
            raise EncryptionError("OpenABE recovered an invalid DEK length.")
        return dek

    def has_issued_user_key(self, principal_id: str, attributes: Sequence[str]) -> bool:
        """Return whether a provider-local attribute key already exists."""
        normalized_attributes = tuple(sorted({attribute.strip() for attribute in attributes if attribute.strip()}))
        if not normalized_attributes:
            return False
        principal_reference = hashlib.sha256(principal_id.encode("utf-8")).hexdigest()
        attribute_reference = hashlib.sha256("|".join(normalized_attributes).encode("utf-8")).hexdigest()
        result = self._run(
            """
            set -euo pipefail
            principal="$(printf '%s' "$1" | base64 --decode)"
            attribute_reference="$(printf '%s' "$2" | base64 --decode)"
            if [ -s "/authority/users/$principal/$attribute_reference.key" ]; then printf 'yes'; else printf 'no'; fi
            """,
            principal_reference,
            attribute_reference,
        )
        return result == "yes"

    def _run(self, script: str, *arguments: str) -> str:
        self._authority_directory.mkdir(parents=True, exist_ok=True)
        encoded_arguments = [base64.b64encode(argument.encode("utf-8")).decode("ascii") for argument in arguments]
        # Transient Docker failures (daemon hiccup, exit 125, timeout) are retried;
        # an OpenABE failure inside the container (e.g. a denied decryption) is
        # deterministic and is never retried.
        for attempt in range(1, _DOCKER_ATTEMPTS + 1):
            try:
                completed = subprocess.run(
                    self._command(encoded_arguments),
                    input=script.encode("utf-8"),
                    check=False,
                    capture_output=True,
                    text=False,
                    timeout=60,
                )
            except OSError as exc:
                if attempt < _DOCKER_ATTEMPTS:
                    time.sleep(2.0 * attempt)
                    continue
                raise ExternalServiceError("OpenABE Docker command dispatch is unavailable in the current runtime.") from exc
            except subprocess.TimeoutExpired as exc:
                if attempt < _DOCKER_ATTEMPTS:
                    time.sleep(2.0 * attempt)
                    continue
                raise ExternalServiceError("OpenABE provider operation timed out.") from exc
            if completed.returncode == _DOCKER_RUN_ERROR and attempt < _DOCKER_ATTEMPTS:
                time.sleep(2.0 * attempt)
                continue
            break
        if completed.returncode != 0:
            raise EncryptionError("OpenABE CP-ABE operation failed.")
        return completed.stdout.decode("utf-8").strip()

    def _command(self, encoded_arguments: Sequence[str]) -> list[str]:
        """Build an isolated one-shot command for the configured tool image."""
        mount = f"type=bind,src={self._authority_directory},dst={self._container_authority_directory}"
        return [
            "docker", "run", "--rm", "-i", "--network", "none", "--mount", mount,
            "--workdir", self._container_authority_directory,
            "--entrypoint", "/bin/bash", self._openabe_image,
            "-s", "--", *encoded_arguments,
        ]

    @staticmethod
    def _validated_image(value: str) -> str:
        image = value.strip()
        if not image or any(character.isspace() or character == "\x00" for character in image):
            raise ConfigurationError("OpenABE Docker image must be a non-empty image reference without whitespace.")
        return image

    @staticmethod
    def _validated_host_directory(value: str) -> Path:
        directory = Path(value).expanduser()
        if not value.strip() or not directory.is_absolute():
            raise ConfigurationError("OpenABE authority directory must be an absolute host path.")
        return directory.resolve()

    @classmethod
    def _validated_container_key_reference(cls, value: str) -> str:
        path = PurePosixPath(value)
        root = PurePosixPath(cls._container_authority_directory)
        if not value.startswith(f"{cls._container_authority_directory}/") or "\x00" in value or ".." in path.parts or root not in path.parents:
            raise ConfigurationError("OpenABE user key reference must remain below the provider authority mount.")
        return str(path)


# Kept as a source-compatible import name for callers that import the provider
# directly; it now dispatches exclusively through the Docker tool image.
OpenABECommandProvider = OpenABEDockerProvider
