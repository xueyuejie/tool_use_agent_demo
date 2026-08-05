# trace.py：用于记录工具调用的结构化追踪与错误定义（中文注释）
# - ToolError: 工具调用错误，包含是否可重试的标志
# - Attempt: 单次工具调用尝试的记录
# - Trace: 多次尝试的集合与简单查询方法
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolError(Exception):
    message: str
    retryable: bool = True
    details: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"ToolError(message={self.message}, retryable={self.retryable}, details={self.details})"


@dataclass
class Attempt:
    tool: str
    args: Dict[str, Any]
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None


@dataclass
class Trace:
    attempts: List[Attempt] = field(default_factory=list)

    def add_attempt(self, attempt: Attempt) -> None:
        self.attempts.append(attempt)

    def last_result(self):
        for a in reversed(self.attempts):
            if a.success and a.result is not None:
                return a.result
        return None
