"""Small application shell used to validate local configuration safely."""

from __future__ import annotations

from dataclasses import dataclass

from hp_rag.config.settings import Settings
from hp_rag.core.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class ApplicationStatus:
    environment: str
    dataset: str
    status: str
    external_services_configured: bool

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "dataset": self.dataset,
            "environment": self.environment,
            "external_services_configured": self.external_services_configured,
            "status": self.status,
        }


class HP_RAGApplication:
    """Composition root before service implementations are registered by later phases."""

    def __init__(self, settings: Settings):
        self._settings = settings

    @classmethod
    def from_environment(cls) -> "HP_RAGApplication":
        return cls(Settings.from_environment())

    def start(self) -> ApplicationStatus:
        if self._settings.ablation_variant:
            raise ConfigurationError(
                "HP_RAG_ABLATION_VARIANT is experiment-only and cannot start the normal application."
            )
        if self._settings.protected_mode:
            raise ConfigurationError(
                "Protected mode requires ProtectedRuntimeFactory with injected secrets and real providers."
            )
        self._settings.ensure_runtime_directories()
        return ApplicationStatus(
            environment=self._settings.environment,
            dataset=self._settings.dataset_name,
            status="foundation_ready",
            external_services_configured=bool(
                self._settings.ollama_base_url and self._settings.ollama_model
            ),
        )
