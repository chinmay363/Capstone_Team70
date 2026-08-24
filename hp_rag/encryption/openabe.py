"""WSL command provider for OpenABE ciphertext-policy envelope encryption."""

from __future__ import annotations

import base64
import hashlib
import platform
import subprocess
from pathlib import PurePosixPath
from typing import Sequence

from hp_rag.exceptions import ConfigurationError, EncryptionError, ExternalServiceError
from hp_rag.interfaces.providers import AttributeBasedEncryptionProvider


class OpenABECommandProvider(AttributeBasedEncryptionProvider):
    """Use OpenABE's CP-ABE command tools behind the provider boundary.

    Authority master material and issued attribute keys remain in the WSL Linux
    filesystem. The application database receives only OpenABE ciphertexts.
    """

    _scheme = "CP"

    def __init__(
        self,
        openabe_root: str,
        authority_directory: str,
        distribution: str = "Ubuntu",
    ) -> None:
        self._openabe_root = self._validated_posix_path(openabe_root, "OpenABE root")
        self._authority_directory = self._validated_posix_path(authority_directory, "authority directory")
        if not distribution.strip():
            raise ConfigurationError("WSL distribution is required for OpenABE.")
        self._distribution = distribution

    def setup(self) -> None:
        self._run(
            """
            set -euo pipefail
            umask 077
            root="$(printf '%s' "$1" | base64 --decode)"
            authority="$(printf '%s' "$2" | base64 --decode)"
            export LD_LIBRARY_PATH="$root/deps/root/lib:${LD_LIBRARY_PATH:-}"
            mkdir -p "$authority/users" "$authority/.work"
            chmod 700 "$authority" "$authority/users" "$authority/.work"
            if [ ! -s "$authority/authority.mpk.cpabe" ] || [ ! -s "$authority/authority.msk.cpabe" ]; then
                cd "$authority"
                "$root/cli/oabe_setup" -s CP -p authority
                chmod 600 authority.msk.cpabe authority.mpk.cpabe
            fi
            """,
            self._openabe_root,
            self._authority_directory,
        )

    def has_authority_material(self) -> bool:
        """Return whether the provider-local CP-ABE authority files exist."""
        result = self._run(
            """
            set -euo pipefail
            authority="$(printf '%s' "$1" | base64 --decode)"
            if [ -s "$authority/authority.mpk.cpabe" ] && [ -s "$authority/authority.msk.cpabe" ]; then printf 'yes'; else printf 'no'; fi
            """,
            self._authority_directory,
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
            root="$(printf '%s' "$1" | base64 --decode)"
            authority="$(printf '%s' "$2" | base64 --decode)"
            export LD_LIBRARY_PATH="$root/deps/root/lib:${LD_LIBRARY_PATH:-}"
            policy="$(printf '%s' "$3" | base64 --decode)"
            encoded_dek="$(printf '%s' "$4" | base64 --decode)"
            work="$(mktemp -d "$authority/.work/protect.XXXXXX")"
            trap 'rm -rf "$work"' EXIT
            printf '%s' "$encoded_dek" | base64 --decode > "$work/dek.bin"
            "$root/cli/oabe_enc" -s CP -p "$authority/authority" -e "$policy" -i "$work/dek.bin" -o "$work/dek.cpabe" >/dev/null
            base64 --wrap=0 "$work/dek.cpabe"
            """,
            self._openabe_root,
            self._authority_directory,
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
            root="$(printf '%s' "$1" | base64 --decode)"
            authority="$(printf '%s' "$2" | base64 --decode)"
            export LD_LIBRARY_PATH="$root/deps/root/lib:${LD_LIBRARY_PATH:-}"
            principal="$(printf '%s' "$3" | base64 --decode)"
            attribute_reference="$(printf '%s' "$4" | base64 --decode)"
            attributes="$(printf '%s' "$5" | base64 --decode)"
            directory="$authority/users/$principal"
            base="$directory/$attribute_reference"
            key="$base.key"
            mkdir -p "$directory"
            chmod 700 "$directory"
            if [ ! -s "$key" ]; then
                "$root/cli/oabe_keygen" -s CP -p "$authority/authority" -i "$attributes" -o "$base" >/dev/null
                chmod 600 "$key"
            fi
            printf '%s' "$key"
            """,
            self._openabe_root,
            self._authority_directory,
            principal_reference,
            attribute_reference,
            attribute_list,
        )
        return self._validated_posix_path(output, "OpenABE user key reference")

    def recover_dek(self, protected_dek: bytes, user_key_reference: str) -> bytes:
        if not protected_dek:
            raise EncryptionError("OpenABE-protected DEK is required.")
        key_reference = self._validated_posix_path(user_key_reference, "OpenABE user key reference")
        self.setup()
        encoded_envelope = base64.b64encode(protected_dek).decode("ascii")
        output = self._run(
            """
            set -euo pipefail
            umask 077
            root="$(printf '%s' "$1" | base64 --decode)"
            authority="$(printf '%s' "$2" | base64 --decode)"
            export LD_LIBRARY_PATH="$root/deps/root/lib:${LD_LIBRARY_PATH:-}"
            key="$(printf '%s' "$3" | base64 --decode)"
            envelope="$(printf '%s' "$4" | base64 --decode)"
            work="$(mktemp -d "$authority/.work/recover.XXXXXX")"
            trap 'rm -rf "$work"' EXIT
            printf '%s' "$envelope" | base64 --decode > "$work/dek.cpabe"
            "$root/cli/oabe_dec" -s CP -p "$authority/authority" -k "$key" -i "$work/dek.cpabe" -o "$work/dek.bin" >/dev/null
            base64 --wrap=0 "$work/dek.bin"
            """,
            self._openabe_root,
            self._authority_directory,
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
            authority="$(printf '%s' "$1" | base64 --decode)"
            principal="$(printf '%s' "$2" | base64 --decode)"
            attribute_reference="$(printf '%s' "$3" | base64 --decode)"
            if [ -s "$authority/users/$principal/$attribute_reference.key" ]; then printf 'yes'; else printf 'no'; fi
            """,
            self._authority_directory,
            principal_reference,
            attribute_reference,
        )
        return result == "yes"

    def _run(self, script: str, *arguments: str) -> str:
        encoded_arguments = [base64.b64encode(argument.encode("utf-8")).decode("ascii") for argument in arguments]
        command = self._command_for_host(encoded_arguments)
        try:
            completed = subprocess.run(
                command,
                input=script.encode("utf-8"),
                check=False,
                capture_output=True,
                text=False,
                timeout=45,
            )
        except OSError as exc:
            raise ExternalServiceError("OpenABE command dispatch is unavailable in the current runtime.") from exc
        except subprocess.TimeoutExpired as exc:
            raise ExternalServiceError("OpenABE provider operation timed out.") from exc
        if completed.returncode != 0:
            raise EncryptionError("OpenABE CP-ABE operation failed.")
        return completed.stdout.decode("utf-8").strip()

    def _command_for_host(self, encoded_arguments: Sequence[str]) -> list[str]:
        """Build the host-appropriate process command without duplicating OpenABE logic."""
        host_system = platform.system().casefold()
        if host_system == "windows":
            return ["wsl.exe", "-d", self._distribution, "--", "bash", "-s", "--", *encoded_arguments]
        if host_system == "linux":
            return ["bash", "-s", "--", *encoded_arguments]
        raise ExternalServiceError(
            f"OpenABE command provider is unsupported on host platform '{platform.system()}'."
        )

    @staticmethod
    def _validated_posix_path(value: str, label: str) -> str:
        path = PurePosixPath(value)
        if not value.startswith("/") or "\x00" in value or ".." in path.parts:
            raise ConfigurationError(f"{label} must be an absolute WSL path without parent traversal.")
        return str(path)
