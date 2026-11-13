"""E0 and E4/E5 must use the same answer instruction for every answer style."""

import importlib
import re
from pathlib import Path

import pytest

from hp_rag.generation import ollama as protected


def _baseline_instructions() -> dict[str, str]:
    # The baseline module imports langchain at load time; read its table from source.
    source = Path("baselines/enron/generator.py").read_text(encoding="utf-8")
    block = source.split("ANSWER_STYLE_INSTRUCTIONS = ", 1)[1].split("\n}\n", 1)[0] + "\n}"
    return eval(block, {})  # literal dict of strings


def test_protected_and_baseline_answer_styles_are_identical() -> None:
    assert _baseline_instructions() == protected.ANSWER_STYLE_INSTRUCTIONS


def test_concise_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HP_RAG_EVAL_ANSWER_STYLE", raising=False)
    assert protected.answer_style_instruction() == "Answer in a single, concise sentence."


def test_complete_style_is_selectable_and_unknown_styles_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HP_RAG_EVAL_ANSWER_STYLE", "complete")
    assert "every specific detail" in protected.answer_style_instruction()
    monkeypatch.setenv("HP_RAG_EVAL_ANSWER_STYLE", "verbose")
    with pytest.raises(ValueError):
        protected.answer_style_instruction()
