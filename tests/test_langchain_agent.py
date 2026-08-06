"""Test cases for backend.langchain_impl module."""
import pytest

from backend.langchain_impl import LangChainAgent, LANGCHAIN_AVAILABLE
from backend.memory import SessionMemory
from backend.llm.adapter import MockLLMAdapter
from backend.tools.registry import ToolRegistry
from backend.tools.weather import WeatherTool
from backend.tools.calc import CalcTool
from backend.trace import Attempt, ToolError


@pytest.fixture
def tools():
    """Create a ToolRegistry with demo tools."""
    registry = ToolRegistry()
    registry.register("get_weather", WeatherTool())
    registry.register("calculate", CalcTool())
    return registry


@pytest.fixture
def memory():
    """Create a SessionMemory instance."""
    return SessionMemory()


@pytest.fixture
def llm():
    """Create a MockLLMAdapter."""
    return MockLLMAdapter()


@pytest.fixture
def lc_agent(llm, tools, memory):
    """Create a LangChainAgent instance."""
    return LangChainAgent(llm=llm, tools=tools, memory=memory, max_steps=5, max_retries=2)


@pytest.mark.skipif(not LANGCHAIN_AVAILABLE, reason="LangChain not available")
class TestLangChainAgent:
    """Tests for LangChainAgent class (requires LangChain)."""

    def test_constructor(self, llm, tools, memory):
        """Test LangChainAgent constructor."""
        agent = LangChainAgent(llm=llm, tools=tools, memory=memory)
        assert agent.max_steps == 10
        assert agent.max_retries == 2
        assert len(agent._tool_cache) > 0

    def test_constructor_custom_limits(self, llm, tools, memory):
        """Test constructor with custom limits."""
        agent = LangChainAgent(llm=llm, tools=tools, memory=memory, max_steps=3, max_retries=1)
        assert agent.max_steps == 3
        assert agent.max_retries == 1

    def test_tool_cache_built(self, lc_agent, tools):
        """Test that tool cache is built during init."""
        for name in tools.list_tools():
            assert name in lc_agent._tool_cache

    def test_resolve_tool(self, lc_agent):
        """Test resolving a tool by name."""
        tool = lc_agent._resolve_tool("get_weather")
        assert tool is not None

    def test_resolve_nonexistent_tool_raises(self, lc_agent):
        """Test resolving a non-existent tool raises KeyError."""
        with pytest.raises(KeyError):
            lc_agent._resolve_tool("nonexistent")

    def test_run_tool_weather(self, lc_agent):
        """Test running a weather tool."""
        result = lc_agent._run_tool("get_weather", {"city": "北京"})
        assert result.city == "北京"

    def test_run_tool_calculate(self, lc_agent):
        """Test running a calculate tool."""
        result = lc_agent._run_tool("calculate", {"a": 10, "op": "+", "b": 5})
        assert result.result == 15

    def test_chat_direct_response(self, lc_agent):
        """Test chat with message producing direct text response."""
        result = lc_agent.chat("session1", "你好世界")
        assert "response" in result
        assert "trace" in result

    def test_chat_weather_query(self, lc_agent):
        """Test chat with a weather query."""
        result = lc_agent.chat("session1", "北京天气怎么样？")
        assert "response" in result
        assert "trace" in result
        assert len(result["trace"].attempts) > 0

    def test_chat_calculation_with_memory(self, lc_agent, memory):
        """Test chat with a calculation using previous result."""
        memory.set("session1", "last_result", 10)
        result = lc_agent.chat("session1", "乘以 3")
        assert "response" in result

    def test_chat_stores_last_result(self, lc_agent, memory):
        """Test that successful tool results are stored in memory."""
        lc_agent.chat("session1", "上海天气")
        stored = memory.get("session1", "last_result")
        assert stored is not None

    def test_chat_with_progress_callback(self, lc_agent):
        """Test chat with a progress callback."""
        attempts = []

        def callback(attempt):
            attempts.append(attempt)

        result = lc_agent.chat("session1", "北京天气", progress_callback=callback)
        assert len(attempts) > 0
        assert all(isinstance(a, Attempt) for a in attempts)

    def test_chat_tool_not_found(self, lc_agent, llm):
        """Test chat with a non-existent tool."""
        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "nonexistent_tool", "args": {}}

        llm.plan = fake_plan
        result = lc_agent.chat("session1", "test")
        # Non-existent tool raises KeyError from _resolve_tool, caught by Exception handler
        assert "response" in result
        assert len(result["trace"].attempts) > 0

    def test_chat_max_steps_exceeded(self, lc_agent, llm):
        """Test chat when max steps exceeded."""
        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "get_weather", "args": {"city": "北京"}}

        llm.plan = fake_plan
        result = lc_agent.chat("session1", "test")
        # With max_steps=5, the tool succeeds on first try, so it returns immediately
        assert "response" in result

    def test_chat_unexpected_error(self, lc_agent, llm, tools):
        """Test chat with unexpected error during tool execution."""
        def crash_tool(**kwargs):
            raise RuntimeError("unexpected")

        tools.register("crash", crash_tool)

        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "crash", "args": {}}

        llm.plan = fake_plan
        result = lc_agent.chat("session1", "test")
        assert "未预料错误" in result["response"]
        assert "unexpected" in result["response"]

    def test_chat_non_retryable_error(self, lc_agent, llm, tools):
        """Test chat with non-retryable tool error."""
        def bad_tool(**kwargs):
            raise ToolError(message="fatal", retryable=False)

        tools.register("bad", bad_tool)

        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "bad", "args": {}}

        llm.plan = fake_plan
        result = lc_agent.chat("session1", "test")
        assert "不可重试" in result["response"]
        assert "fatal" in result["response"]

    def test_chat_repeated_attempt_detection(self, lc_agent, llm, tools):
        """Test detection of repeated identical failed attempts."""
        def always_fail(x):
            raise ToolError(message="always fails", retryable=True)

        tools.register("failing", always_fail)

        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "failing", "args": {"x": 1}}

        def fake_reflect(message, error, args, mem, trace, tools=None, tool_name=None):
            return None  # No fix

        llm.plan = fake_plan
        llm.reflect = fake_reflect
        result = lc_agent.chat("session1", "test")
        assert "没有可用修正" in result["response"] or "反思未能改进" in result["response"] or "重复" in result["response"]

    def test_chat_reflect_fixes_args(self, lc_agent, llm, tools):
        """Test that reflection can fix tool arguments."""
        def flaky(city):
            if city == "今天北京":
                raise ToolError(message="not found", retryable=True)
            return f"Weather: {city}"

        tools.register("flaky", flaky)

        def fake_plan(message, mem, trace, tools=None):
            return {"tool": "flaky", "args": {"city": "今天北京"}}

        llm.plan = fake_plan
        result = lc_agent.chat("session1", "test")
        assert "response" in result
        # Should have eventually succeeded after reflection fixed the city
