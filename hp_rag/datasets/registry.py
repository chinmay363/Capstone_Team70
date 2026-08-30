"""Configuration-selected dataset adapter registry."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from hp_rag.exceptions import DatasetError
from hp_rag.interfaces.providers import DatasetAdapter

DatasetAdapterFactory = Callable[[Path], DatasetAdapter]


class DatasetAdapterRegistry:
    """Creates registered adapters without core-pipeline dataset conditionals."""

    def __init__(self) -> None:
        self._factories: dict[str, DatasetAdapterFactory] = {}

    def register(self, dataset_name: str, factory: DatasetAdapterFactory) -> None:
        normalized_name = dataset_name.strip().lower()
        if not normalized_name:
            raise DatasetError("Dataset adapter name must not be empty.")
        if normalized_name in self._factories:
            raise DatasetError(f"Dataset adapter '{normalized_name}' is already registered.")
        self._factories[normalized_name] = factory

    def create(self, dataset_name: str, dataset_path: Path) -> DatasetAdapter:
        normalized_name = dataset_name.strip().lower()
        try:
            return self._factories[normalized_name](dataset_path)
        except KeyError as exc:
            raise DatasetError(f"No adapter is registered for dataset '{normalized_name}'.") from exc

    @property
    def registered_datasets(self) -> frozenset[str]:
        return frozenset(self._factories)


def default_dataset_registry() -> DatasetAdapterRegistry:
    """Build the current registry without core-pipeline dataset conditionals."""
    from hp_rag.datasets.enron import EnronAdapter
    from hp_rag.datasets.financebench import FinanceBenchDatasetAdapter

    registry = DatasetAdapterRegistry()
    registry.register("enron", EnronAdapter)
    registry.register("financebench", FinanceBenchDatasetAdapter)
    return registry
