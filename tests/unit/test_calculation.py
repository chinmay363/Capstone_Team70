"""Restricted arithmetic helper tests."""

from __future__ import annotations

from decimal import Decimal

import pytest

from hp_rag.generation.calculation import AuthorizationSafeCalculator, CalculationHelper
from hp_rag.domain.models import DocumentChunk
from hp_rag.exceptions import ConfigurationError


def context() -> tuple[DocumentChunk, ...]:
    return (DocumentChunk("financebench", "report", "report:0", 0, "Revenue was 100 and cash was 25."),)


def test_calculation_helper_performs_safe_authorized_arithmetic() -> None:
    helper = CalculationHelper()
    result = helper.calculate("100 / 25", context())

    assert result.value == Decimal("4")
    assert helper.percentage("25", "100", context()).value == Decimal("25")
    assert helper.percentage_change("100", "25", context()).value == Decimal("300")


def test_calculator_rejects_chunk_not_in_authorized_handoff() -> None:
    unauthorized = DocumentChunk("financebench", "report", "report:private", 1, "999")

    with pytest.raises(ConfigurationError, match="authorization-approved"):
        AuthorizationSafeCalculator().calculate("999 + 100", (*context(), unauthorized), ("report:0",))


@pytest.mark.parametrize("expression", ["100 / 0", "100 + 999", "__import__('os').system('whoami')", "100 ** 2"])
def test_calculation_helper_rejects_unsafe_or_unsupported_expressions(expression: str) -> None:
    with pytest.raises(ConfigurationError):
        CalculationHelper().calculate(expression, context())
