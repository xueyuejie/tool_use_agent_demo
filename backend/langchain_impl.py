"""
基于 LangChain 的 Agent 实现。

使用 LangChain BaseTool / StructuredTool 封装工具调用，保留 plan -> 工具执行 -> 反思重试 流程。
若 LangChain 不可用，回退到 backend.agent.Agent。
"""
from typing import Any, Callable, Dict, Optional

from backend.llm.adapter import LLMAdapter
from backend.memory import SessionMemory
from backend.tools.registry import ToolNotFound, ToolRegistry
from backend.trace import Attempt, ToolError, Trace

try:
    from langchain_core.tools import BaseTool, StructuredTool

    LANGCHAIN_AVAILABLE = True
except ImportError:  # pragma: no cover
    BaseTool = None  # type: ignore
    StructuredTool = None  # type: ignore
    LANGCHAIN_AVAILABLE = False


class LangChainAgent:
    """LangChain Agent：通过 BaseTool.invoke 执行工具。"""

    def __init__(
        self,
        llm: LLMAdapter,
        tools: ToolRegistry,
        memory: SessionMemory,
        max_steps: int = 10,
        max_retries: int = 2,
    ):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.max_steps = max_steps
        self.max_retries = max_retries
        self._tool_cache: Dict[str, Any] = {}
        if LANGCHAIN_AVAILABLE:
            self._build_tool_cache()

    def _build_tool_cache(self) -> None:
        for name in self.tools.list_tools():
            self._resolve_tool(name)

    def _resolve_tool(self, name: str) -> Any:
        if name in self._tool_cache:
            return self._tool_cache[name]

        registered = self.tools.get(name)
        if registered is None:
            raise KeyError(f"Tool '{name}' is not registered")

        if isinstance(registered, BaseTool):
            self._tool_cache[name] = registered
            return registered

        if callable(registered):
            if StructuredTool is not None:
                self._tool_cache[name] = StructuredTool.from_function(
                    func=registered,
                    name=name,
                    description=getattr(registered, "__doc__", None) or name,
                )
            else:
                self._tool_cache[name] = registered
            return self._tool_cache[name]

        raise TypeError(f"Unsupported tool type for '{name}'")

    def _run_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        tool = self._resolve_tool(tool_name)
        if BaseTool is not None and isinstance(tool, BaseTool):
            return tool.invoke(args)
        return tool(**args)

    def chat(
        self,
        session_id: str,
        message: str,
        progress_callback: Optional[Callable[[Attempt], None]] = None,
    ) -> Dict[str, Any]:
        if not LANGCHAIN_AVAILABLE:
            from backend.agent import Agent

            agent = Agent(
                llm=self.llm,
                tools=self.tools,
                memory=self.memory,
                max_steps=self.max_steps,
                max_retries=self.max_retries,
            )
            return agent.chat(session_id, message)

        trace = Trace()
        steps = 0
        final_response = None

        while steps < self.max_steps:
            steps += 1
            mem_snapshot = self.memory.get_store(session_id)
            plan = self.llm.plan(message, mem_snapshot, trace, tools=self.tools)
            if plan.get("tool") is None:
                return {"response": plan.get("response", ""), "trace": trace}

            tool_name = plan["tool"]
            args = plan.get("args", {})

            attempts = 0
            seen: set[str] = set()
            while attempts <= self.max_retries:
                attempts += 1
                sig = str(sorted(args.items()))
                if sig in seen and attempts > 1:
                    attempt = Attempt(
                        tool=tool_name,
                        args=args,
                        success=False,
                        result=None,
                        error="repeated identical attempt",
                    )
                    trace.add_attempt(attempt)
                    if progress_callback:
                        progress_callback(attempt)
                    return {"response": "停止：重复相同失败调用", "trace": trace}
                seen.add(sig)

                try:
                    result = self._run_tool(tool_name, args)
                    attempt = Attempt(
                        tool=tool_name,
                        args=args,
                        success=True,
                        result=result,
                        error=None,
                    )
                    trace.add_attempt(attempt)
                    if progress_callback:
                        progress_callback(attempt)

                    self.memory.set(
                        session_id,
                        "last_result",
                        result if not isinstance(result, (int, float, str)) else result,
                    )
                    response_text = self.llm.format_result(tool_name, result)
                    # 保存中间结果，继续循环进行多步推理
                    self.memory.set(session_id, f"step_{steps}_result", result)
                    final_response = response_text
                    break  # 跳出 attempt 循环，继续外层 steps 循环
                except ToolError as te:
                    attempt = Attempt(
                        tool=tool_name,
                        args=args,
                        success=False,
                        result=None,
                        error=str(te),
                    )
                    trace.add_attempt(attempt)
                    if progress_callback:
                        progress_callback(attempt)
                    if not te.retryable:
                        return {"response": f"不可重试的工具错误: {te.message}", "trace": trace}

                    new_args = self.llm.reflect(
                        message,
                        te,
                        args,
                        mem_snapshot,
                        trace,
                        tools=self.tools,
                        tool_name=tool_name,
                    )
                    if not new_args:
                        if attempts > self.max_retries:
                            return {
                                "response": f"工具失败且没有可用修正: {te.message}",
                                "trace": trace,
                            }
                        continue

                    merged = dict(args)
                    merged.update(new_args)
                    if merged == args:
                        return {"response": f"反思未能改进参数: {te.message}", "trace": trace}
                    args = merged
                except ToolNotFound:
                    return {"response": f"工具未找到: {tool_name}", "trace": trace}
                except Exception as e:
                    attempt = Attempt(
                        tool=tool_name,
                        args=args,
                        success=False,
                        result=None,
                        error=str(e),
                    )
                    trace.add_attempt(attempt)
                    if progress_callback:
                        progress_callback(attempt)
                    return {"response": f"工具执行出现未预料错误: {e}", "trace": trace}

        # 达到最大步骤限制，返回最后结果
        if final_response:
            return {"response": final_response, "trace": trace}
        return {"response": "达到最大步骤限制，停止处理。", "trace": trace}
