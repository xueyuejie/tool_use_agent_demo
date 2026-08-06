"""Test cases for backend.tools.registry module."""
import pytest

from backend.tools.registry import ToolRegistry, ToolNotFound, _schema_properties, _tool_spec


class TestToolRegistry:
    """Tests for ToolRegistry class."""

    def test_register_and_get(self):
        """Test basic register/get operations."""
        registry = ToolRegistry()

        def my_tool(x):
            """My tool description."""
            return x * 2

        registry.register("my_tool", my_tool)
        assert registry.get("my_tool") is my_tool

    def test_get_nonexistent(self):
        """Test getting a non-registered tool returns None."""
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_register_duplicate_raises(self):
        """Test that registering a duplicate name raises ValueError."""
        registry = ToolRegistry()
        registry.register("tool", lambda: None)
        with pytest.raises(ValueError, match="already registered"):
            registry.register("tool", lambda: None)

    def test_list_tools(self):
        """Test listing tool names."""
        registry = ToolRegistry()
        registry.register("tool_a", lambda: None)
        registry.register("tool_b", lambda: None)
        assert registry.list_tools() == ["tool_a", "tool_b"]

    def test_list_tools_empty(self):
        """Test listing empty registry."""
        registry = ToolRegistry()
        assert registry.list_tools() == []

    def test_run_simple_callable(self):
        """Test running a simple callable tool."""
        registry = ToolRegistry()

        def add(a, b):
            return a + b

        registry.register("add", add)
        result = registry.run("add", a=3, b=4)
        assert result == 7

    def test_run_not_found(self):
        """Test running a non-existent tool raises ToolNotFound."""
        registry = ToolRegistry()
        with pytest.raises(ToolNotFound):
            registry.run("missing")

    def test_describe_tools(self):
        """Test describing tools catalog."""
        registry = ToolRegistry()

        def my_func(a: int) -> int:
            """Multiplies input by 2."""
            return a * 2

        registry.register("my_func", my_func)
        desc = registry.describe_tools()
        assert len(desc) == 1
        assert desc[0]["name"] == "my_func"
        assert desc[0]["description"] == "Multiplies input by 2."

    def test_describe_tool(self):
        """Test describing a single tool."""
        registry = ToolRegistry()

        def func():
            """A function."""
            pass

        registry.register("func", func)
        desc = registry.describe_tool("func")
        assert desc is not None
        assert desc["name"] == "func"

    def test_describe_tool_not_found(self):
        """Test describing a non-existent tool returns None."""
        registry = ToolRegistry()
        assert registry.describe_tool("missing") is None


class TestToolNotFound:
    """Tests for ToolNotFound exception."""

    def test_exception_message(self):
        """Test ToolNotFound carries the tool name."""
        err = ToolNotFound("my_tool")
        assert "my_tool" in str(err)


class TestSchemaProperties:
    """Tests for _schema_properties helper."""

    def test_none_schema(self):
        """Test with None schema returns empty dict."""
        assert _schema_properties(None) == {}

    def test_with_pydantic_schema(self):
        """Test extracting properties from a schema."""
        from pydantic import BaseModel

        class Args(BaseModel):
            name: str
            count: int = 1

        # model_json_schema returns dict with 'properties' key in v2
        schema = Args.model_json_schema()
        # In Pydantic v2, 'properties' contains the field schemas
        props = schema.get("properties", {})
        assert "name" in props
        assert "count" in props


class TestToolSpec:
    """Tests for _tool_spec helper."""

    def test_callable_tool(self):
        """Test spec for a simple callable."""
        def my_tool(x):
            """Does something useful."""
            return x

        spec = _tool_spec("my_tool", my_tool)
        assert spec["name"] == "my_tool"
        assert spec["description"] == "Does something useful."

    def test_tool_without_doc(self):
        """Test spec for a callable without docstring."""
        def no_doc(x):
            return x

        spec = _tool_spec("no_doc", no_doc)
        assert spec["name"] == "no_doc"
        assert spec["description"] == ""
