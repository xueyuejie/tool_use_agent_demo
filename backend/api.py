import json
import os
from dataclasses import asdict, is_dataclass
from queue import Queue
from threading import Thread
from typing import Any, Dict, Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.llm.adapter import MockLLMAdapter, OpenAIAdapter
from backend.langchain_impl import LangChainAgent
from backend.memory import SessionMemory
from backend.tools.calc import CalcTool
from backend.tools.registry import ToolRegistry
from backend.tools.weather import WeatherTool


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


app = FastAPI(title="LangChain Agent SSE API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 加载 .env 文件中的环境变量（必须在读取 OPENAI_API_KEY 之前调用）
load_dotenv()

# 根据环境配置选择真实 OpenAI 还是回退 Mock
if os.environ.get("OPENAI_API_KEY"):
    llm_adapter = OpenAIAdapter()
else:
    llm_adapter = MockLLMAdapter()

_tools = ToolRegistry()
_tools.register("get_weather", WeatherTool())
_tools.register("calculate", CalcTool())
_memory = SessionMemory()
_agent = LangChainAgent(llm=llm_adapter, tools=_tools, memory=_memory, max_steps=10, max_retries=2)


def serialize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: serialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize_value(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: serialize_value(v) for k, v in vars(value).items()}
    return str(value)


def serialize_attempt(attempt: Any) -> Dict[str, Any]:
    return {
        "tool": attempt.tool,
        "args": serialize_value(attempt.args),
        "success": attempt.success,
        "result": serialize_value(attempt.result),
        "error": attempt.error,
    }


def format_sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat")
async def chat(request: ChatRequest) -> Dict[str, Any]:
    session_id = request.session_id or str(uuid4())
    result = _agent.chat(session_id, request.message)
    return {"session_id": session_id, "response": result["response"], "trace": [serialize_attempt(attempt) for attempt in result["trace"].attempts]}


@app.post("/chat/stream")
async def chat_stream(request: Request) -> StreamingResponse:
    payload = await request.json()
    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise HTTPException(status_code=400, detail="message is required")

    session_id = payload.get("session_id") or str(uuid4())
    event_queue: "Queue[tuple[str, Any]]" = Queue()

    def progress_callback(attempt: Any) -> None:
        event_queue.put(("attempt", serialize_attempt(attempt)))

    def run_agent() -> None:
        try:
            result = _agent.chat(session_id, message, progress_callback=progress_callback)
            event_queue.put(("done", {"session_id": session_id, "response": result["response"], "trace": [serialize_attempt(attempt) for attempt in result["trace"].attempts]}))
        except Exception as exc:
            event_queue.put(("error", {"message": str(exc)}))

    thread = Thread(target=run_agent, daemon=True)
    thread.start()

    def event_generator():
        yield format_sse("status", {"message": "agent_started", "session_id": session_id})
        while True:
            event_type, data = event_queue.get()
            if event_type == "attempt":
                yield format_sse("attempt", data)
            elif event_type == "done":
                yield format_sse("response", data)
                break
            elif event_type == "error":
                yield format_sse("error", data)
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")
