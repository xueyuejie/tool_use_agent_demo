from typing import Any, Dict, List, Optional

try:
    from langchain_core.tools import BaseTool
except ImportError:  # pragma: no cover
    BaseTool = None  # type: ignore

class ToolNotFound(Exception):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Any] = {}

    def register(self, name: str, tool: Any) -> None:
        if name in self._tools:
            raise ValueError(f"Tool '{name}' already registered")
        self._tools[name] = tool

    def get(self, name: str) -> Optional[Any]:
        return self._tools.get(name)

    def run(self, name: str, *args, **kwargs):
        tool = self.get(name)
        if tool is None:
            raise ToolNotFound(name)
        if BaseTool is not None and isinstance(tool, BaseTool):
            return tool.invoke(kwargs)
        return tool(*args, **kwargs)

    def list_tools(self):
        return sorted(self._tools.keys())
