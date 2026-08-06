"""Test cases for backend.api module."""
import json
import pytest

from fastapi.testclient import TestClient

from backend.api import (
    app,
    ChatRequest,
    serialize_value,
    serialize_attempt,
    format_sse,
)
from backend.trace import Attempt, ToolError


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestChatRequest:
    """Tests for ChatRequest model."""

    def test_valid_request(self):
        """Test creating a valid ChatRequest."""
        req = ChatRequest(message="Hello")
        assert req.message == "Hello"
        assert req.session_id is None

    def test_request_with_session_id(self):
        """Test creating a request with session_id."""
        req = ChatRequest(session_id="test123", message="Hi")
        assert req.session_id == "test123"
        assert req.message == "Hi"

    def test_request_empty_message(self):
        """Test that empty message is allowed (no min_length validation)."""
        req = ChatRequest(message="")
        assert req.message == ""

    def test_request_missing_message(self):
        """Test that missing message field raises error."""
        with pytest.raises(Exception):
            ChatRequest()


class TestSerializeValue:
    """Tests for serialize_value helper."""

    def test_primitive_values(self):
        """Test serializing primitive values."""
        assert serialize_value(None) is None
        assert serialize_value("hello") == "hello"
        assert serialize_value(42) == 42
        assert serialize_value(3.14) == 3.14
        assert serialize_value(True) is True

    def test_dict(self):
        """Test serializing a nested dict."""
        val = {"a": 1, "b": {"c": 2}}
        result = serialize_value(val)
        assert result == {"a": 1, "b": {"c": 2}}

    def test_list(self):
        """Test serializing a list."""
        val = [1, 2, {"a": 3}]
        result = serialize_value(val)
        assert result == [1, 2, {"a": 3}]

    def test_dataclass(self):
        """Test serializing a dataclass."""
        from dataclasses import dataclass

        @dataclass
        class Point:
            x: int
            y: int

        result = serialize_value(Point(x=1, y=2))
        assert result == {"x": 1, "y": 2}

    def test_object_with_dict(self):
        """Test serializing an object with __dict__."""
        class Simple:
            def __init__(self):
                self.name = "test"
                self.value = 42

        obj = Simple()
        result = serialize_value(obj)
        assert result == {"name": "test", "value": 42}


class TestSerializeAttempt:
    """Tests for serialize_attempt helper."""

    def test_successful_attempt(self):
        """Test serializing a successful attempt."""
        att = Attempt(tool="get_weather", args={"city": "北京"}, success=True, result="28°C", error=None)
        result = serialize_attempt(att)
        assert result["tool"] == "get_weather"
        assert result["args"] == {"city": "北京"}
        assert result["success"] is True
        assert result["result"] == "28°C"
        assert result["error"] is None

    def test_failed_attempt(self):
        """Test serializing a failed attempt."""
        att = Attempt(tool="calc", args={"a": 1}, success=False, result=None, error="division by zero")
        result = serialize_attempt(att)
        assert result["success"] is False
        assert result["result"] is None
        assert result["error"] == "division by zero"


class TestFormatSSE:
    """Tests for format_sse helper."""

    def test_basic_sse(self):
        """Test basic SSE formatting."""
        result = format_sse("event1", {"key": "value"})
        assert result.startswith("event: event1")
        assert "data:" in result
        assert '"key"' in result
        assert '"value"' in result

    def test_sse_with_unicode(self):
        """Test SSE with unicode characters."""
        result = format_sse("msg", {"text": "你好"})
        assert "你好" in result

    def test_sse_structure(self):
        """Test SSE format structure (separated by newlines)."""
        result = format_sse("evt", {"data": 1})
        # SSE format: "event: evt\ndata: {...}\n\n"
        assert result.startswith("event: evt\n")
        assert "data:" in result
        assert result.endswith("\n\n")


class TestChatEndpoint:
    """Tests for /chat endpoint."""

    def test_chat_success(self, client):
        """Test successful chat request."""
        response = client.post("/chat", json={"message": "你好世界"})
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert "response" in data
        assert "trace" in data

    def test_chat_with_session_id(self, client):
        """Test chat with existing session_id."""
        response = client.post(
            "/chat",
            json={"session_id": "test_session", "message": "北京天气"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "test_session"

    def test_chat_empty_message(self, client):
        """Test chat with empty message still returns response (no validation)."""
        response = client.post("/chat", json={"message": ""})
        assert response.status_code == 200  # Empty message is allowed by /chat endpoint

    def test_chat_weather_query(self, client):
        """Test chat with weather query."""
        response = client.post("/chat", json={"message": "上海天气"})
        assert response.status_code == 200
        data = response.json()
        assert len(data["trace"]) > 0


class TestChatStreamEndpoint:
    """Tests for /chat/stream endpoint."""

    def test_stream_success(self, client):
        """Test successful streaming request."""
        response = client.post("/chat/stream", json={"message": "你好"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    def test_stream_empty_message(self, client):
        """Test streaming with empty message returns error."""
        response = client.post("/chat/stream", json={"message": ""})
        assert response.status_code == 400

    def test_stream_with_session_id(self, client):
        """Test streaming with session_id."""
        response = client.post(
            "/chat/stream",
            json={"session_id": "s1", "message": "Hello"},
        )
        assert response.status_code == 200

    def test_stream_missing_message(self, client):
        """Test streaming with missing message field."""
        response = client.post("/chat/stream", json={})
        assert response.status_code == 400
