"""Provider-backed module benchmark boundary.

The CLI deliberately does not manufacture provider observations.  A live
adapter is supplied by the protected composition and receives the immutable
manifest plus selected models.  It must call the real OpenABE/MinIO/OpenDP/
TenSEAL/PPRG/lifecycle services and return the corresponding benchmark result.
This keeps fixture replay available while preventing a live command from
quietly becoming a mock benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from evaluation.stagewise.manifests import EvaluationManifest


@dataclass(frozen=True, slots=True)
class LiveModuleRequest:
    dataset: str
    module: str
    manifest: EvaluationManifest
    embedding_provider: str
    embedding_model: str | None
    ollama_base_url: str | None
    generation_model: str | None


class LiveModuleAdapter(Protocol):
    """A protected-runtime adapter; fixture data is not accepted here."""
    def run_live_module(self, request: LiveModuleRequest) -> Mapping[str, Any]: ...


def run_live_module(adapter: LiveModuleAdapter, request: LiveModuleRequest) -> dict[str, Any]:
    result = dict(adapter.run_live_module(request))
    records, metrics = result.get("records"), result.get("metrics")
    if not isinstance(records, list) or not isinstance(metrics, Mapping):
        raise ValueError("Live module adapters must return records and metrics.")
    return {"records": records, "metrics": dict(metrics)}


# These adapters intentionally accept real service callables rather than JSON
# observations.  Protected-composition factories use them to bind IAM/PEP/KMA,
# OpenDP retrieval, TenSEAL refinement, ResponsePrivacyService, and lifecycle
# services without importing those services into plaintext benchmark code.
def access_control_live(scenarios: Sequence[Mapping[str, Any]], execute: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import access_control_benchmark
    return access_control_benchmark(scenarios, execute)


def dp_live(queries: Sequence[Mapping[str, Any]], plain_retrieve: Callable[[Mapping[str, Any]], Mapping[str, Any]], dp_retrieve: Callable[[Mapping[str, Any]], Mapping[str, Any]], top_k: int) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import dp_benchmark
    return dp_benchmark(queries, plain_retrieve, dp_retrieve, top_k)


def ckks_live(queries: Sequence[Mapping[str, Any]], refine: Callable[[Sequence[float], Mapping[str, Sequence[float]], int], Sequence[Mapping[str, Any]]], top_k: int) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import ckks_benchmark
    return ckks_benchmark(queries, refine, top_k)


def pprg_live(challenges: Sequence[Mapping[str, Any]], protect: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import pprg_benchmark
    return pprg_benchmark(challenges, protect)


def audit_live(events: Sequence[Any], expected_event_types: Sequence[str]) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import audit_benchmark
    return audit_benchmark(events, expected_event_types)


def deletion_live(**observed: Any) -> dict[str, Any]:
    from evaluation.stagewise.benchmarks import deletion_benchmark
    return deletion_benchmark(**observed)
