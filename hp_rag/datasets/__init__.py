"""Dataset adapters and registry."""

from hp_rag.datasets.enron import EnronAdapter
from hp_rag.datasets.financebench import FinanceBenchDatasetAdapter, FinanceBenchQuestion
from hp_rag.datasets.ingestion import DatasetIngestionResult, DatasetIngestionRunner
from hp_rag.datasets.registry import DatasetAdapterRegistry, default_dataset_registry

__all__ = [
    "DatasetAdapterRegistry", "EnronAdapter", "FinanceBenchDatasetAdapter",
    "FinanceBenchQuestion", "DatasetIngestionResult", "DatasetIngestionRunner",
    "default_dataset_registry",
]
