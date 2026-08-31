"""Restricted deterministic arithmetic over values evidenced in authorized context."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Sequence

from hp_rag.domain.models import DocumentChunk
from hp_rag.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class CalculationResult:
    expression: str
    value: Decimal


class CalculationHelper:
    """Evaluate arithmetic AST nodes only after evidence-bound operand validation."""

    _number = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")

    def calculate(self, expression: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        if not expression.strip() or not authorized_chunks:
            raise ConfigurationError("Calculation requires an expression and authorized context.")
        normalized_expression = expression.replace(",", "").strip()
        self._validate_operands(normalized_expression, authorized_chunks)
        try:
            tree = ast.parse(normalized_expression, mode="eval")
        except SyntaxError as exc:
            raise ConfigurationError("Calculation expression is malformed.") from exc
        return CalculationResult(expression, self._evaluate(tree.body))

    def add(self, left: str, right: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"({left}) + ({right})", authorized_chunks)

    def subtract(self, left: str, right: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"({left}) - ({right})", authorized_chunks)

    def multiply(self, left: str, right: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"({left}) * ({right})", authorized_chunks)

    def divide(self, numerator: str, denominator: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"({numerator}) / ({denominator})", authorized_chunks)

    def ratio(self, numerator: str, denominator: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.divide(numerator, denominator, authorized_chunks)

    def percentage(self, numerator: str, denominator: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"(({numerator}) / ({denominator})) * 100", authorized_chunks)

    def percentage_change(self, current: str, previous: str, authorized_chunks: Sequence[DocumentChunk]) -> CalculationResult:
        return self.calculate(f"(({current}) - ({previous})) / ({previous}) * 100", authorized_chunks)

    def _validate_operands(self, expression: str, authorized_chunks: Sequence[DocumentChunk]) -> None:
        authorized_numbers = {
            value.replace(",", "")
            for chunk in authorized_chunks
            for value in self._number.findall(chunk.content)
        }
        operands = self._number.findall(expression)
        if not operands or any(value.replace(",", "") not in authorized_numbers for value in operands):
            raise ConfigurationError("Calculation operands must be present in authorized context.")

    def _evaluate(self, node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            try:
                return Decimal(str(node.value))
            except InvalidOperation as exc:
                raise ConfigurationError("Calculation number is invalid.") from exc
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = self._evaluate(node.left), self._evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ConfigurationError("Calculation division by zero is not allowed.")
            return left / right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ConfigurationError("Calculation supports only addition, subtraction, multiplication, and division.")


class AuthorizationSafeCalculator:
    """Require the same exact authorization handoff used by post-context helpers."""

    def __init__(self, helper: CalculationHelper | None = None) -> None:
        self._helper = helper or CalculationHelper()

    def calculate(
        self,
        expression: str,
        authorized_chunks: Sequence[DocumentChunk],
        authorized_chunk_ids: Sequence[str],
    ) -> CalculationResult:
        chunks = tuple(authorized_chunks)
        if tuple(chunk.chunk_id for chunk in chunks) != tuple(authorized_chunk_ids):
            raise ConfigurationError("Calculator input is not exactly the authorization-approved chunk sequence.")
        return self._helper.calculate(expression, chunks)
