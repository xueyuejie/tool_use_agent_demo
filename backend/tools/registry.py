from typing import Any, Dict, List, Optional

try:
    from langchain_core.tools import BaseTool
except ImportError:  # pragma: no cover
    BaseTool = None  # type: ignore

def _schema_properties(schema: Any) -> Dict[str, Any]:
    if schema is None:
        return {}
    if hasattr(schema, "model_json_schema"):
        return schema.model_json_schema().get("properties", {})
    if hasattr(schema, "schema"):
        return schema.schema().get("properties", {})
    return {}


def _tool_spec(name: str, tool: Any) -> Dict[str, Any]:
    if BaseTool is not None and isinstance(tool, BaseTool):
        return {
            "name": tool.name or name,
            "description": tool.description or "",
            "parameters": _schema_properties(tool.args_schema),
        }
    if callable(tool):
        return {
            "name": name,
            "description": (getattr(tool, "__doc__", None) or "").strip(),
            "parameters": {},
        }
    return {"name": name, "description": "", "parameters": {}}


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

    def describe_tools(self) -> List[Dict[str, Any]]:
        return [_tool_spec(name, self._tools[name]) for name in self.list_tools()]

    def describe_tool(self, name: str) -> Optional[Dict[str, Any]]:
        tool = self.get(name)
        if tool is None:
            return None
        return _tool_spec(name, tool)
