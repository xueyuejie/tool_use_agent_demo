from typing import Any, Dict, Optional
from backend.tools.registry import ToolRegistry

# 实现 LLM 适配器接口：
# - LLMAdapter: 抽象接口，定义,包含 plan/reflect/format_result

class LLMAdapter:
    def plan(
        self,
        message: str,
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
    ) -> Dict[str, Any]:
        """返回一个字典，
        示例：{"tool": "get_weather", "args": {"city": "上海"}}
        如果工具为None，适配器将在'response'中返回响应文本。
        """
        raise NotImplementedError()

    def reflect(
        self,
        message: str,
        error: Exception,
        previous_args: Dict[str, Any],
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
        tool_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """尝试生成新参数重试工具调用。若无建议更改，返回None。"""
        raise NotImplementedError()

    def format_result(self, tool_name: str, result: Any) -> str:
        raise NotImplementedError()