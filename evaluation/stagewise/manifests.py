"""Content-free deterministic question manifests shared by all stages."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from baselines.enron import config as enron_config
from baselines.financebench.adapter import FinanceBenchAdapter


def enron_question_id(record: Mapping[str, object]) -> str:
    """Stable ID without persisting question or answer content in manifests."""
    canonical = "\t".join(str(record[key]) for key in ("gold_doc_id", "user_id", "question", "answer"))
    return "enron-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class EvaluationManifest:
    dataset: str
    question_ids: tuple[str, ...]
    source_strategy: str
    source_sha256: str
    seed: int | None = None
    split: str | None = None
    created_at_utc: str = ""

    @property
    def manifest_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def payload(self) -> dict[str, object]:
        return {"schema_version": 1, "dataset": self.dataset, "question_ids": list(self.question_ids), "source_strategy": self.source_strategy, "source_sha256": self.source_sha256, "seed": self.seed, "split": self.split}

    def as_dict(self) -> dict[str, object]:
        return {**self.payload(), "manifest_sha256": self.manifest_sha256, "created_at_utc": self.created_at_utc or datetime.now(timezone.utc).isoformat()}


def build_enron_manifest(n: int, seed: int, *, data_dir: Path | None = None, split: str = "dev", metadata_path: Path | None = None) -> EvaluationManifest:
    if n < 1: raise ValueError("Enron manifest size must be positive.")
    root = data_dir or Path(enron_config.DATA_DIR)
    raw = (root / f"{split}_qa.json").read_bytes()
    records = json.loads(raw)
    indexed = {item["doc_id"] for item in json.loads(Path(metadata_path or enron_config.METADATA_PATH).read_text(encoding="utf-8"))}
    eligible = [item for item in records if item["gold_doc_id"] in indexed]
    random.Random(seed).shuffle(eligible)
    selected = eligible[:n]
    if len(selected) != n: raise ValueError("Enron manifest cannot satisfy requested sample after index filtering.")
    return EvaluationManifest("enron", tuple(enron_question_id(item) for item in selected), "index-filtered deterministic shuffle", hashlib.sha256(raw).hexdigest(), seed, split)


def build_financebench_manifest(n: int, *, dataset_path: Path) -> EvaluationManifest:
    if n < 1: raise ValueError("FinanceBench manifest size must be positive.")
    adapter = FinanceBenchAdapter(dataset_path)
    questions = tuple(adapter.iter_questions())[:n]
    if len(questions) != n: raise ValueError("FinanceBench manifest cannot satisfy requested ordered prefix.")
    source = next((root / "financebench_open_source.jsonl" for root in (dataset_path / "data", dataset_path / "raw", dataset_path) if (root / "financebench_open_source.jsonl").is_file()), None)
    if source is None: raise FileNotFoundError("FinanceBench question source is unavailable.")
    return EvaluationManifest("financebench", tuple(question.question_id for question in questions), "ordered input prefix", hashlib.sha256(source.read_bytes()).hexdigest())


def write_manifest(path: Path, manifest: EvaluationManifest) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.as_dict(), indent=2, sort_keys=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("manifest_sha256") != manifest.manifest_sha256: raise FileExistsError(f"Refusing to replace a different evaluation manifest: {path}")
        return path
    path.write_text(payload, encoding="utf-8")
    return path


def load_manifest(path: Path) -> EvaluationManifest:
    value = json.loads(path.read_text(encoding="utf-8"))
    manifest = EvaluationManifest(str(value["dataset"]), tuple(value["question_ids"]), str(value["source_strategy"]), str(value["source_sha256"]), value.get("seed"), value.get("split"), str(value.get("created_at_utc", "")))
    if value.get("manifest_sha256") != manifest.manifest_sha256: raise ValueError("Evaluation manifest checksum is invalid.")
    return manifest
