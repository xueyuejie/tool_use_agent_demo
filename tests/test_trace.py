"""Test cases for backend.trace module."""
import pytest

from backend.trace import ToolError, Attempt, Trace


class TestToolError:
    """Tests for ToolError dataclass."""

    def test_basic_creation(self):
        """Test creating a ToolError with basic fields."""
        err = ToolError(message="test error")
        assert err.message == "test error"
        assert err.retryable is True
        assert err.details == {}

    def test_non_retryable(self):
        """Test creating a non-retryable ToolError."""
        err = ToolError(message="fatal", retryable=False)
        assert err.retryable is False

    def test_with_details(self):
        """Test ToolError with additional details."""
        err = ToolError(message="not found", retryable=True, details={"city": "Unknown"})
        assert err.details == {"city": "Unknown"}

    def test_str_representation(self):
        """Test string representation."""
        err = ToolError(message="error", retryable=False, details={"key": "val"})
        s = str(err)
        assert "error" in s
        assert "False" in s
        assert "val" in s

    def test_is_exception(self):
        """Test that ToolError is an Exception."""
        err = ToolError(message="test")
        assert isinstance(err, Exception)

    def test_can_be_raised(self):
        """Test that ToolError can be raised and caught."""
        with pytest.raises(ToolError) as exc_info:
            raise ToolError(message="raised error", retryable=True)
        assert exc_info.value.message == "raised error"


class TestAttempt:
    """Tests for Attempt dataclass."""

    def test_successful_attempt(self):
        """Test creating a successful attempt."""
        att = Attempt(tool="get_weather", args={"city": "北京"}, success=True, result=28.5)
        assert att.tool == "get_weather"
        assert att.args == {"city": "北京"}
        assert att.success is True
        assert att.result == 28.5
        assert att.error is None

    def test_failed_attempt(self):
        """Test creating a failed attempt."""
        att = Attempt(tool="get_weather", args={"city": "Unknown"}, success=False, error="city not found")
        assert att.success is False
        assert att.result is None
        assert att.error == "city not found"


class TestTrace:
    """Tests for Trace dataclass."""

    def test_empty_trace(self):
        """Test creating an empty trace."""
        trace = Trace()
        assert trace.attempts == []
        assert trace.last_result() is None

    def test_add_attempt(self):
        """Test adding an attempt to trace."""
        trace = Trace()
        att = Attempt(tool="calc", args={"a": 2}, success=True, result=4)
        trace.add_attempt(att)
        assert len(trace.attempts) == 1
        assert trace.attempts[0].tool == "calc"

    def test_last_result_returns_latest_success(self):
        """Test last_result returns the latest successful result."""
        trace = Trace()
        trace.add_attempt(Attempt(tool="calc", args={}, success=False, error="fail"))
        trace.add_attempt(Attempt(tool="calc", args={}, success=True, result=10))
        assert trace.last_result() == 10

    def test_last_result_ignores_failed(self):
        """Test last_result skips failed attempts."""
        trace = Trace()
        trace.add_attempt(Attempt(tool="calc", args={}, success=False, error="fail"))
        assert trace.last_result() is None

    def test_last_result_with_result_none(self):
        """Test last_result skips successful attempts with None result."""
        trace = Trace()
        trace.add_attempt(Attempt(tool="tool", args={}, success=True, result=None))
        assert trace.last_result() is None

    def test_last_result_searchs_backwards(self):
        """Test last_result finds the most recent successful result."""
        trace = Trace()
        trace.add_attempt(Attempt(tool="a", args={}, success=True, result=1))
        trace.add_attempt(Attempt(tool="b", args={}, success=True, result=2))
        trace.add_attempt(Attempt(tool="c", args={}, success=True, result=3))
        assert trace.last_result() == 3

    def test_last_result_after_failure(self):
        """Test last_result finds previous success after a failure."""
        trace = Trace()
        trace.add_attempt(Attempt(tool="a", args={}, success=True, result=100))
        trace.add_attempt(Attempt(tool="b", args={}, success=False, error="fail"))
        assert trace.last_result() == 100
