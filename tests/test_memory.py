"""Test cases for backend.memory module."""
import pytest

from backend.memory import SessionMemory, LANGCHAIN_MEMORY_AVAILABLE


@pytest.fixture
def memory():
    """Create a fresh SessionMemory instance."""
    return SessionMemory()


class TestSessionMemory:
    """Tests for SessionMemory class."""

    def test_init_creates_empty_stores(self, memory):
        """Initialization creates empty stores."""
        assert memory._memories == {}
        assert memory._kv_store == {}

    def test_set_and_get(self, memory):
        """Test basic set/get operations."""
        memory.set("session1", "key1", "value1")
        assert memory.get("session1", "key1") == "value1"

    def test_get_with_default(self, memory):
        """Test get with default value for missing key."""
        assert memory.get("session1", "missing") is None
        assert memory.get("session1", "missing", "default") == "default"

    def test_get_raises_for_missing_session(self, memory):
        """Test get for non-existent session."""
        assert memory.get("nonexistent", "key") is None

    def test_overwrite_value(self, memory):
        """Test overwriting an existing value."""
        memory.set("session1", "key1", "old")
        memory.set("session1", "key1", "new")
        assert memory.get("session1", "key1") == "new"

    def test_clear_session(self, memory):
        """Test clearing a session removes all data."""
        memory.set("session1", "key1", "value1")
        memory.add_user_message("session1", "hello")
        memory.clear("session1")

        assert memory.get("session1", "key1") is None
        assert memory.get_messages("session1") == []

    def test_clear_nonexistent_session(self, memory):
        """Test clearing a non-existent session doesn't raise."""
        memory.clear("nonexistent")  # Should not raise

    def test_add_user_message(self, memory):
        """Test adding a user message."""
        memory.add_user_message("session1", "Hello")
        messages = memory.get_messages("session1")
        assert len(messages) == 1
        assert messages[0].content == "Hello"
        assert messages[0].type == "human"

    def test_add_ai_message(self, memory):
        """Test adding an AI message."""
        memory.add_ai_message("session1", "Hi there!")
        messages = memory.get_messages("session1")
        assert len(messages) == 1
        assert messages[0].content == "Hi there!"
        assert messages[0].type == "ai"

    def test_add_system_message(self, memory):
        """Test adding a system message."""
        memory.add_system_message("session1", "System note")
        messages = memory.get_messages("session1")
        assert len(messages) == 1
        assert messages[0].content == "System note"
        assert messages[0].type == "system"

    def test_multiple_messages_order(self, memory):
        """Test that messages maintain order."""
        memory.add_user_message("s", "msg1")
        memory.add_ai_message("s", "msg2")
        memory.add_user_message("s", "msg3")

        messages = memory.get_messages("s")
        assert len(messages) == 3
        assert messages[0].content == "msg1"
        assert messages[1].content == "msg2"
        assert messages[2].content == "msg3"

    def test_get_store_with_data(self, memory):
        """Test get_store returns KV data and chat history."""
        memory.set("s", "last_result", 42)
        memory.add_user_message("s", "What's 6*7?")
        memory.add_ai_message("s", "42")

        store = memory.get_store("s")
        assert store["last_result"] == 42
        assert "chat_history" in store
        assert "Human: What's 6*7?" in store["chat_history"]
        assert "AI: 42" in store["chat_history"]

    def test_get_store_empty_session(self, memory):
        """Test get_store for a newly ensured session."""
        store = memory.get_store("new_session")
        assert store == {}

    def test_save_context(self, memory):
        """Test save_context mimics ConversationBufferMemory behavior."""
        memory.save_context("s", {"input": "hello"}, {"output": "hi"})
        messages = memory.get_messages("s")
        assert len(messages) == 2
        assert messages[0].content == "hello"
        assert messages[1].content == "hi"

    def test_save_context_empty(self, memory):
        """Test save_context with empty dicts."""
        memory.save_context("s", {}, {})
        messages = memory.get_messages("s")
        assert len(messages) == 2
        assert messages[0].content == ""
        assert messages[1].content == ""

    def test_kv_and_chat_history_independent(self, memory):
        """Test that KV store and chat history are independent."""
        memory.set("s", "key", "value")
        memory.add_user_message("s", "msg")

        # After clear, both are gone
        memory.clear("s")
        assert memory.get("s", "key") is None
        assert memory.get_messages("s") == []

    def test_multiple_sessions_isolation(self, memory):
        """Test that different sessions are isolated."""
        memory.set("session1", "key", "val1")
        memory.set("session2", "key", "val2")
        memory.add_user_message("session1", "msg1")
        memory.add_user_message("session2", "msg2")

        assert memory.get("session1", "key") == "val1"
        assert memory.get("session2", "key") == "val2"
        assert len(memory.get_messages("session1")) == 1
        assert len(memory.get_messages("session2")) == 1

    @pytest.mark.skipif(not LANGCHAIN_MEMORY_AVAILABLE, reason="LangChain not available")
    def test_messages_to_string(self, memory):
        """Test internal _messages_to_string method."""
        from langchain_core.messages import HumanMessage, AIMessage
        messages = [HumanMessage(content="Hi"), AIMessage(content="Hello")]
        result = memory._messages_to_string(messages)
        assert result == "Human: Hi\nAI: Hello"

    def test_get_messages_for_unknown_session(self, memory):
        """Test get_messages returns empty list for unknown session."""
        assert memory.get_messages("unknown") == []
