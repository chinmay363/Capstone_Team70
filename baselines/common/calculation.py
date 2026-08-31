"""Safe deterministic arithmetic for plaintext baseline evidence."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Sequence

from baselines.common.models import BaselineChunk


@dataclass(frozen=True, slots=True)
class CalculationResult:
    expression: str
    value: Decimal


class SafeCalculator:
    """Evaluate only basic arithmetic whose numeric operands occur in context."""

    _number = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")

    def calculate(self, expression: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        if not expression.strip() or not chunks:
            raise ValueError("Calculation requires an expression and retrieved context.")
        normalized = expression.replace(",", "").strip()
        known_numbers = {value.replace(",", "") for chunk in chunks for value in self._number.findall(chunk.content)}
        operands = self._number.findall(normalized)
        if not operands or any(value.replace(",", "") not in known_numbers for value in operands):
            raise ValueError("Calculation operands must occur in retrieved context.")
        try:
            tree = ast.parse(normalized, mode="eval")
        except SyntaxError as exc:
            raise ValueError("Calculation expression is malformed.") from exc
        return CalculationResult(expression, self._evaluate(tree.body))

    def add(self, left: str, right: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"({left}) + ({right})", chunks)

    def subtract(self, left: str, right: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"({left}) - ({right})", chunks)

    def multiply(self, left: str, right: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"({left}) * ({right})", chunks)

    def divide(self, numerator: str, denominator: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"({numerator}) / ({denominator})", chunks)

    def ratio(self, numerator: str, denominator: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.divide(numerator, denominator, chunks)

    def percentage(self, numerator: str, denominator: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"(({numerator}) / ({denominator})) * 100", chunks)

    def percentage_change(self, current: str, previous: str, chunks: Sequence[BaselineChunk]) -> CalculationResult:
        return self.calculate(f"(({current}) - ({previous})) / ({previous}) * 100", chunks)

    def _evaluate(self, node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            try:
                return Decimal(str(node.value))
            except InvalidOperation as exc:
                raise ValueError("Calculation number is invalid.") from exc
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = self._evaluate(node.left), self._evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ValueError("Calculation division by zero is not allowed.")
            return left / right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("Calculation supports only addition, subtraction, multiplication, and division.")
