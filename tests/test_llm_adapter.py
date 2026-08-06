"""Test cases for backend.llm.llm_adapter module."""
import pytest

from backend.llm.adapter import LLMAdapter, MockLLMAdapter, OpenAIAdapter
from backend.tools.registry import ToolRegistry
from backend.tools.weather import WeatherTool
from backend.tools.calc import CalcTool
from backend.trace import Trace


@pytest.fixture
def tools():
    """Create a ToolRegistry with demo tools."""
    registry = ToolRegistry()
    registry.register("get_weather", WeatherTool())
    registry.register("calculate", CalcTool())
    return registry


@pytest.fixture
def mock_llm():
    """Create a MockLLMAdapter."""
    return MockLLMAdapter()


@pytest.fixture
def trace():
    """Create an empty Trace."""
    return Trace()


class TestLLMAdapter:
    """Tests for LLMAdapter abstract class."""

    def test_plan_not_implemented(self):
        """Test that plan raises NotImplementedError."""
        adapter = LLMAdapter()
        with pytest.raises(NotImplementedError):
            adapter.plan("message", {}, Trace())

    def test_reflect_not_implemented(self):
        """Test that reflect raises NotImplementedError."""
        adapter = LLMAdapter()
        with pytest.raises(NotImplementedError):
            adapter.reflect("msg", Exception(), {}, {}, Trace())

    def test_format_result_not_implemented(self):
        """Test that format_result raises NotImplementedError."""
        adapter = LLMAdapter()
        with pytest.raises(NotImplementedError):
            adapter.format_result("tool", "result")


class TestMockLLMAdapter:
    """Tests for MockLLMAdapter class."""

    def test_plan_weather_query(self, mock_llm, tools, trace):
        """Test planning a weather query for known city."""
        plan = mock_llm.plan("北京天气怎么样？", {}, trace, tools=tools)
        assert plan["tool"] == "get_weather"
        assert plan["args"] == {"city": "北京"}

    def test_plan_weather_query_all_cities(self, mock_llm, tools, trace):
        """Test planning weather query for all known cities."""
        for city in ["上海", "北京", "重庆"]:
            plan = mock_llm.plan(f"{city}天气", {}, trace, tools=tools)
            assert plan["tool"] == "get_weather"
            assert plan["args"] == {"city": city}

    def test_plan_calculation_with_memory(self, mock_llm, tools, trace):
        """Test planning a multiplication using last result from memory."""
        memory = {"last_result": 10}
        plan = mock_llm.plan("乘以 3", memory, trace, tools=tools)
        assert plan["tool"] == "calculate"
        assert plan["args"] == {"a": 10, "op": "*", "b": 3}

    def test_plan_calculation_english(self, mock_llm, tools, trace):
        """Test planning a multiplication with English keyword."""
        memory = {"last_result": 5}
        plan = mock_llm.plan("multiply by 4", memory, trace, tools=tools)
        assert plan["tool"] == "calculate"
        assert plan["args"] == {"a": 5, "op": "*", "b": 4}

    def test_plan_calc_without_last_result(self, mock_llm, tools, trace):
        """Test planning calculation without last result returns text response."""
        plan = mock_llm.plan("乘以 3", {}, trace, tools=tools)
        assert plan["tool"] is None
        assert "没有可用" in plan["response"]

    def test_plan_unknown_city_uses_raw_text(self, mock_llm, tools, trace):
        """Test planning with '今天' keyword passes full message as city."""
        plan = mock_llm.plan("今天查下天气", {}, trace, tools=tools)
        assert plan["tool"] == "get_weather"
        assert plan["args"] == {"city": "今天查下天气"}

    def test_plan_default_response(self, mock_llm, tools, trace):
        """Test plan returns text response for unrecognized message."""
        plan = mock_llm.plan("你好世界", {}, trace, tools=tools)
        assert plan["tool"] is None
        assert len(plan["response"]) > 0

    def test_reflect_fix_city_with_jintian(self, mock_llm, trace, tools):
        """Test reflect removes '今天' from city argument."""
        from backend.trace import ToolError
        error = ToolError(message="city not found", retryable=True)
        result = mock_llm.reflect(
            "查天气", error, {"city": "今天北京"}, {}, trace, tools=tools, tool_name="get_weather"
        )
        assert result == {"city": "北京"}

    def test_reflect_no_suggestion(self, mock_llm, trace, tools):
        """Test reflect returns None when no fix is needed."""
        from backend.trace import ToolError
        error = ToolError(message="other error", retryable=True)
        result = mock_llm.reflect(
            "msg", error, {"city": "北京"}, {}, trace, tools=tools, tool_name="get_weather"
        )
        assert result is None

    def test_format_result_weather(self, mock_llm):
        """Test formatting weather result."""
        from backend.tools.weather import WeatherResult
        result = WeatherResult(city="上海", temp_c=32.0)
        text = mock_llm.format_result("get_weather", result)
        assert "上海" in text
        assert "32.0" in text

    def test_format_result_calc(self, mock_llm):
        """Test formatting calculation result."""
        from backend.tools.calc import CalcResult
        result = CalcResult(a=10, op="+", b=5, result=15)
        text = mock_llm.format_result("calculate", result)
        assert "10" in text
        assert "+" in text
        assert "15" in text

    def test_format_result_unknown_tool(self, mock_llm):
        """Test formatting result for unknown tool."""
        text = mock_llm.format_result("unknown", "raw_result")
        assert text == "raw_result"


class TestOpenAIAdapter:
    """Tests for OpenAIAdapter class."""

    def test_init_default(self):
        """Test default initialization."""
        adapter = OpenAIAdapter()
        assert adapter.api_key is None
        assert adapter.model == "gpt-3.5-turbo"

    def test_init_custom(self):
        """Test custom initialization."""
        adapter = OpenAIAdapter(api_key="test_key", model="gpt-4")
        assert adapter.api_key == "test_key"
        assert adapter.model == "gpt-4"
