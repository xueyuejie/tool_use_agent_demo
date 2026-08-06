# memory.py：基于 LangChain 的会话内存实现
# - 用途：保存短期多轮上下文，如 last_result、用户偏好等
# - 使用 LangChain 的 InMemoryChatMessageHistory 管理对话历史
# - 支持 KV 存储用于存储非对话数据（如工具执行结果）
from typing import Any, Dict, List, Optional
from dataclasses import is_dataclass, asdict

try:
    from langchain_core.chat_history import InMemoryChatMessageHistory
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

    LANGCHAIN_MEMORY_AVAILABLE = True
except ImportError:  # pragma: no cover
    InMemoryChatMessageHistory = None  # type: ignore
    HumanMessage = None  # type: ignore
    AIMessage = None  # type: ignore
    SystemMessage = None  # type: ignore
    BaseMessage = None  # type: ignore
    LANGCHAIN_MEMORY_AVAILABLE = False


class SessionMemory:
    """基于 LangChain 的会话内存实现。

    使用 InMemoryChatMessageHistory 管理多轮对话历史，
    同时提供 KV 存储用于存储工具执行结果等非对话数据。
    """

    def __init__(self) -> None:
        # session_id -> InMemoryChatMessageHistory (对话历史)
        self._memories: Dict[str, Any] = {}
        # session_id -> key -> value (KV 存储，用于 last_result 等)
        self._kv_store: Dict[str, Dict[str, Any]] = {}

    def _ensure(self, session_id: str) -> None:
        """确保 session_id 对应的存储存在。"""
        if session_id not in self._memories:
            if LANGCHAIN_MEMORY_AVAILABLE and InMemoryChatMessageHistory is not None:
                self._memories[session_id] = InMemoryChatMessageHistory()
            else:
                # 降级：使用简易列表存储消息
                self._memories[session_id] = {"messages": []}
        if session_id not in self._kv_store:
            self._kv_store[session_id] = {}

    def get(self, session_id: str, key: str, default: Optional[Any] = None) -> Any:
        """从 KV 存储获取值。"""
        self._ensure(session_id)
        return self._kv_store[session_id].get(key, default)

    def set(self, session_id: str, key: str, value: Any) -> None:
        """向 KV 存储设置值。"""
        self._ensure(session_id)
        self._kv_store[session_id][key] = value

    def clear(self, session_id: str) -> None:
        """清除会话的所有数据。"""
        if session_id in self._memories:
            if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
                self._memories[session_id], InMemoryChatMessageHistory
            ):
                self._memories[session_id].clear()
            del self._memories[session_id]
        if session_id in self._kv_store:
            del self._kv_store[session_id]

    def get_store(self, session_id: str) -> Dict[str, Any]:
        """获取会话的完整上下文（KV 存储 + 对话历史）。

        返回一个字典，包含：
        - KV 存储的所有键值对（如 last_result）
        - chat_history: 对话历史的字符串表示（供 LLM 使用）
        - messages: 对话消息对象列表
        所有 dataclass 和复杂对象都会被序列化为 LLM 可理解的格式（字典/字符串）。
        """
        self._ensure(session_id)
        context: Dict[str, Any] = dict(self._kv_store[session_id])

        # 添加对话历史
        if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
            self._memories[session_id], InMemoryChatMessageHistory
        ):
            messages = self._memories[session_id].messages
            if messages:
                context["chat_history"] = self._messages_to_string(messages)
                # 直接存储序列化后的 messages，而不是原始对象
                context["messages"] = [self._serialize_for_llm(m) for m in messages]
        else:
            # 降级模式
            msgs = self._memories[session_id].get("messages", [])
            if msgs:
                context["chat_history"] = "\n".join(msgs)

        # 序列化整个 context，确保所有 dataclass 对象（如 WeatherResult, CalcResult）
        # 被转换为标准的 JSON 字典，以便 LLM 能够解析
        return {k: self._serialize_for_llm(v) for k, v in context.items()}

    @staticmethod
    def _serialize_for_llm(value: Any) -> Any:
        """将任意值转换为 LLM 可以理解的 JSON 安全格式。"""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if is_dataclass(value) and not isinstance(value, type):
            # dataclass -> dict
            return asdict(value)
        if isinstance(value, dict):
            return {str(k): SessionMemory._serialize_for_llm(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [SessionMemory._serialize_for_llm(item) for item in value]
        # LangChain BaseMessage -> dict
        if LANGCHAIN_MEMORY_AVAILABLE and BaseMessage is not None and isinstance(value, BaseMessage):
            return {
                "type": value.type,
                "content": value.content,
            }
        # 其他对象：转为字符串
        return str(value)

    def _messages_to_string(self, messages: List[Any]) -> str:
        """将消息列表转换为字符串格式。"""
        lines = []
        for msg in messages:
            if LANGCHAIN_MEMORY_AVAILABLE and BaseMessage is not None and isinstance(msg, BaseMessage):
                role = msg.type  # "human", "ai", "system"
                content = msg.content
                role_map = {"human": "Human", "ai": "AI", "system": "System"}
                lines.append(f"{role_map.get(role, role)}: {content}")
            else:
                lines.append(str(msg))
        return "\n".join(lines)

    def add_user_message(self, session_id: str, content: str) -> None:
        """添加用户消息到对话历史。"""
        self._ensure(session_id)
        if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
            self._memories[session_id], InMemoryChatMessageHistory
        ):
            self._memories[session_id].add_user_message(content)
        else:
            self._memories[session_id]["messages"].append(f"Human: {content}")

    def add_ai_message(self, session_id: str, content: str) -> None:
        """添加 AI 消息到对话历史。"""
        self._ensure(session_id)
        if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
            self._memories[session_id], InMemoryChatMessageHistory
        ):
            self._memories[session_id].add_ai_message(content)
        else:
            self._memories[session_id]["messages"].append(f"AI: {content}")

    def add_system_message(self, session_id: str, content: str) -> None:
        """添加系统消息到对话历史。"""
        self._ensure(session_id)
        if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
            self._memories[session_id], InMemoryChatMessageHistory
        ):
            self._memories[session_id].add_message(SystemMessage(content=content))
        else:
            self._memories[session_id]["messages"].append(f"System: {content}")

    def get_messages(self, session_id: str) -> List[Any]:
        """获取对话消息列表。"""
        self._ensure(session_id)
        if LANGCHAIN_MEMORY_AVAILABLE and isinstance(
            self._memories[session_id], InMemoryChatMessageHistory
        ):
            return self._memories[session_id].messages
        return self._memories[session_id].get("messages", [])

    def save_context(self, session_id: str, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        """保存一轮对话上下文（用户输入和 AI 输出）。

        这是 LangChain Memory 的标准接口，模拟 ConversationBufferMemory.save_context 的行为。
        """
        self._ensure(session_id)
        input_str = list(inputs.values())[0] if inputs else ""
        output_str = list(outputs.values())[0] if outputs else ""
        self.add_user_message(session_id, input_str)
        self.add_ai_message(session_id, output_str)
