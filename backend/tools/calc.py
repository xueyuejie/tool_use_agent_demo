from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool, create_schema_from_function

from backend.trace import ToolError


@dataclass
class CalcResult:
    a: float
    op: str
    b: float
    result: float


def calculate(a: float, op: str, b: float) -> CalcResult:
    """执行简单的四则运算，支持 +, -, *, /。
    当除数为 0 时，抛出不可重试的 ToolError（agent 不应重复尝试）。
    """
    if op == "+":
        r = a + b
    elif op == "-":
        r = a - b
    elif op == "*" or op == "x":
        r = a * b
    elif op == "/":
        if b == 0:
            raise ToolError(message="division by zero", retryable=False, details={"a": a, "b": b})
        r = a / b
    else:
        raise ToolError(message=f"unsupported op '{op}'", retryable=False, details={"op": op})

    return CalcResult(a=a, op=op, b=b, result=r)


class CalcTool(BaseTool):
    name: str = "calculate"
    description: str = "执行四则运算。"
    args_schema: Any = create_schema_from_function("CalcArgs", calculate)

    def _run(self, a: float, op: str, b: float, **kwargs: Any) -> CalcResult:
        return calculate(a, op, b)
