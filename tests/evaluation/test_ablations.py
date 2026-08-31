"""Phase 21 ablation configuration and result-isolation tests."""

from __future__ import annotations

import json

import pytest

from hp_rag.application import HP_RAGApplication
from hp_rag.composition import ProtectedRuntimeFactory, RuntimeSecrets
from hp_rag.config.settings import Settings
from hp_rag.exceptions import ConfigurationError
from experiments.hp_rag.ablations import (
    AblationCatalog,
    AblationMetric,
    AblationResultRepository,
    build_recorded_result,
    build_baseline_historical_result,
)
from experiments.hp_rag.workload import load_enron_workload
from hp_rag.identity import InMemoryUserRepository
from hp_rag.kma import InMemoryProtectedKeyRepository


def _historical_result() -> dict:
    return {
        "summary": {"run_name": "historical", "n": 2},
        "records": [
            {
                "gold_doc_id": "doc-a",
                "retrieved_doc_ids": ["doc-a", "doc-b"],
                "answer": "Alpha answer",
                "gold_answer": "alpha answer",
                "answer_f1": 1.0,
                "judge_correct": 1,
                "timing": {"retrieval_s": 0.1, "generation_s": 0.2, "total_s": 0.3},
            },
            {
                "gold_doc_id": "doc-b",
                "retrieved_doc_ids": ["doc-a"],
                "answer": "wrong",
                "gold_answer": "beta answer",
                "answer_f1": 0.0,
                "judge_correct": 0,
                "timing": {"retrieval_s": 0.2, "generation_s": 0.4, "total_s": 0.6},
            },
        ],
    }


def _metric_values(result):
    return {metric.metric_name: metric for metric in result.metrics}


def test_phase21_catalog_is_immutable_and_defines_required_layer_chain() -> None:
    configurations = AblationCatalog.configurations()
    assert [configuration.variant_id for configuration in configurations] == [
        "baseline", "baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag",
    ]
    assert configurations[0].enabled_layers == ()
    assert configurations[1].enabled_layers == ("abe_encrypted_storage",)
    assert configurations[2].enabled_layers == ("abe_encrypted_storage", "embedding_differential_privacy")
    assert configurations[3].enabled_layers[-1] == "ckks_candidate_refinement"
    assert configurations[-1].experimental_only is False
    assert configurations[-1].disabled_layers == ()
    assert configurations[1].experimental_only is True
    assert configurations[2].fingerprint == AblationCatalog.get("baseline_abe_dp").fingerprint
    assert AblationCatalog.comparisons()["ckks_cost"] == ("baseline_abe_dp", "baseline_abe_dp_he")


def test_historical_baseline_import_is_content_minimized_and_append_only(tmp_path) -> None:
    source = tmp_path / "historical.json"
    source_bytes = json.dumps(_historical_result(), indent=2).encode("utf-8")
    source.write_bytes(source_bytes)
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps({"doc-a": "mail-a", "doc-b": "mail-b"}), encoding="utf-8")

    result = build_baseline_historical_result(source, clusters, "phase21_baseline_sample")
    values = _metric_values(result)
    assert result.configuration.variant_id == "baseline"
    assert result.sample_size == 2
    assert values["retrieval_recall_at_k"].metric_value == 0.5
    assert values["retrieval_precision_at_k"].metric_value == 0.1
    assert values["retrieval_mrr"].metric_value == 0.5
    assert values["answer_exact_match"].metric_value == 0.5
    assert values["he_latency"].status == "NOT_APPLICABLE"
    assert values["answer_faithfulness"].status == "INSUFFICIENT_DATA"
    assert source.read_bytes() == source_bytes
    assert all(all(isinstance(value, (int, float, bool)) for value in record.values()) for record in result.metric_records)

    repository = AblationResultRepository(tmp_path / "results")
    path = repository.write(result)
    payload = path.read_text(encoding="utf-8")
    assert "Alpha answer" not in payload
    assert "gold_answer" not in payload
    with pytest.raises(FileExistsError):
        repository.write(result)


def test_normal_application_and_protected_factory_reject_ablation_environment(tmp_path) -> None:
    application_settings = Settings.from_environment(
        {"HP_RAG_ABLATION_VARIANT": "baseline"}, repository_root=tmp_path
    )
    with pytest.raises(ConfigurationError, match="experiment-only"):
        HP_RAGApplication(application_settings).start()

    protected_settings = Settings.from_environment(
        {
            "HP_RAG_ABLATION_VARIANT": "baseline_abe",
            "HP_RAG_PROTECTED_MODE": "true",
        },
        repository_root=tmp_path,
    )
    secrets = RuntimeSecrets(b"i" * 32, b"a" * 32, b"d" * 32, b"q" * 32)
    with pytest.raises(ConfigurationError, match="experiment-only"):
        ProtectedRuntimeFactory.create(
            protected_settings,
            secrets,
            InMemoryUserRepository(()),
            InMemoryProtectedKeyRepository(),
        )


def test_disabled_layer_cannot_be_reported_as_measured() -> None:
    with pytest.raises(ConfigurationError, match="ckks_candidate_refinement"):
        build_recorded_result(
            "baseline_abe_dp",
            "invalid_he_measurement",
            "enron",
            "enron_qa_0922",
            1,
            (AblationMetric("he_latency", 0.01, "seconds"),),
        )


def test_bounded_enron_workload_selection_is_seeded_and_opaque(tmp_path) -> None:
    (tmp_path / "dev_documents.json").write_text(json.dumps([
        {"doc_id": "secret/mail-a", "text": "one two three four"},
        {"doc_id": "secret/mail-b", "text": "five six seven eight"},
    ]), encoding="utf-8")
    (tmp_path / "dev_qa.json").write_text(json.dumps([
        {"gold_doc_id": "secret/mail-a", "question": "where one?", "answer": "one"},
        {"gold_doc_id": "secret/mail-b", "question": "where five?", "answer": "five"},
    ]), encoding="utf-8")
    first = load_enron_workload(tmp_path, 2, 21, max_words=2)
    second = load_enron_workload(tmp_path, 2, 21, max_words=2)
    assert first == second
    assert all(item.document.document_id.startswith("phase21-") for item in first)
    assert all("secret/mail" not in item.document.document_id for item in first)
    assert all(len(item.document.content.split()) == 2 for item in first)
