"""AST-safe arithmetic calculator tool (no `eval`, `exec`, attributes, or huge exponents)."""

from __future__ import annotations

import ast
import operator
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from groundrag.errors import DomainValidationError
from groundrag.tools.base import ToolResult

if TYPE_CHECKING:
    from collections.abc import Callable

_MAX_ABS_EXPONENT = 1000
_MAX_POW_BASE = 1_000_000.0
_MAX_AST_NODES = 64

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorArgs(BaseModel):
    """Strict argument schema for `calculator` (`extra="forbid"`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expression: str = Field(min_length=1, max_length=256)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise DomainValidationError("Calculator only allows numeric constants.")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        unary_fn = _UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise DomainValidationError(f"Unsupported unary operator: {type(node.op).__name__}")
        return unary_fn(_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_ABS_EXPONENT or abs(left) > _MAX_POW_BASE:
                raise DomainValidationError("Exponent or base exceeds safe calculator bounds.")
            result = pow(left, right)
            if isinstance(result, complex):
                raise DomainValidationError("Complex numbers are not supported by calculator.")
            return float(result)
        bin_fn = _BIN_OPS.get(type(node.op))
        if bin_fn is None:
            raise DomainValidationError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod) and right == 0.0:
            raise DomainValidationError("Division by zero in calculator expression.")
        return float(bin_fn(left, right))
    raise DomainValidationError(
        f"Disallowed syntax in calculator expression: {type(node).__name__}"
    )


def safe_evaluate_expression(expression: str) -> float:
    """Parse and evaluate a bounded arithmetic expression using an AST allow-list."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise DomainValidationError(f"Invalid arithmetic expression: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise DomainValidationError("Calculator expression exceeds maximum AST complexity.")
    return _eval_ast_node(tree)


class CalculatorTool:
    """Safe, read-only arithmetic calculator using AST allow-listing."""

    name: str = "calculator"
    description: str = "Evaluate a safe arithmetic expression (+, -, *, /, //, %, **)."
    consequential: bool = False
    args_schema: type[BaseModel] = CalculatorArgs

    async def run(self, args: BaseModel) -> ToolResult:
        """Evaluate `CalculatorArgs.expression` safely."""
        validated = CalculatorArgs.model_validate(args.model_dump())
        value = safe_evaluate_expression(validated.expression)
        formatted = str(int(value)) if value.is_integer() else f"{value:g}"
        return ToolResult(
            tool_name=self.name,
            output={"expression": validated.expression, "result": value, "formatted": formatted},
            summary=f"{validated.expression} = {formatted}",
        )
