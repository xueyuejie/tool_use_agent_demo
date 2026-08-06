"""
基于 LangChain 的 Agent 实现。

使用 LangChain BaseTool / StructuredTool 封装工具调用，保留 plan -> 工具执行 -> 反思重试 流程。
若 LangChain 不可用，回退到 backend.agent.Agent。
"""
from typing import Any, Callable, Dict, Optional

from backend.logger import get_agent_logger
from backend.llm.adapter import LLMAdapter
from backend.memory import SessionMemory
from backend.tools.registry import ToolNotFound, ToolRegistry
from backend.trace import Attempt, ToolError, Trace

logger = get_agent_logger()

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

        logger.info("=" * 50)
        logger.info(f"AGENT START - Session: {session_id}")
        logger.info(f"Message: {message}")

        # 保存用户消息到对话历史
        self.memory.add_user_message(session_id, message)

        trace = Trace()
        steps = 0
        final_response = None

        while steps < self.max_steps:
            steps += 1
            logger.info(f"--- Step {steps} ---")
            mem_snapshot = self.memory.get_store(session_id)
            plan = self.llm.plan(message, mem_snapshot, trace, tools=self.tools)
            logger.info(f"Plan: {plan}")

            if plan.get("tool") is None:
                response = plan.get("response", "")
                logger.info(f"AGENT FINISH - Response: {response}")
                logger.info("=" * 50)
                # 保存 AI 回复到对话历史
                self.memory.add_ai_message(session_id, response)
                return {"response": response, "trace": trace}

            tool_name = plan["tool"]
            args = plan.get("args", {})
            logger.info(f"Calling tool: {tool_name} with args: {args}")

            attempts = 0
            seen: set[str] = set()
            while attempts <= self.max_retries:
                attempts += 1
                sig = str(sorted(args.items()))
                if sig in seen and attempts > 1:
                    logger.warning(f"Repeated identical attempt for tool {tool_name}")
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
                    logger.info(f"Tool {tool_name} result: {result}")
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
                    logger.info(f"Formatted result: {response_text}")
                    self.memory.set(session_id, f"step_{steps}_result", result)
                    final_response = response_text
                    break  # 跳出 attempt 循环，继续外层 steps 循环
                except ToolError as te:
                    logger.warning(f"Tool error: {te.message} (retryable={te.retryable})")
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
                        logger.error(f"Non-retryable error: {te.message}")
                        return {"response": f"不可重试的工具错误: {te.message}", "trace": trace}

                    logger.info("Attempting reflection...")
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
                        logger.warning("No new args from reflection")
                        if attempts > self.max_retries:
                            return {
                                "response": f"工具失败且没有可用修正: {te.message}",
                                "trace": trace,
                            }
                        continue

                    merged = dict(args)
                    merged.update(new_args)
                    if merged == args:
                        logger.warning("Reflection didn't change args")
                        return {"response": f"反思未能改进参数: {te.message}", "trace": trace}
                    args = merged
                    logger.info(f"Updated args: {args}")
                except ToolNotFound:
                    logger.error(f"Tool not found: {tool_name}")
                    return {"response": f"工具未找到: {tool_name}", "trace": trace}
                except Exception as e:
                    logger.error(f"Unexpected error: {e}")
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
            else:
                # 内层循环因 attempts > max_retries 自然退出（未 break 也未 return）
                logger.error(f"Tool {tool_name} failed after {self.max_retries} retries")
                return {"response": f"工具 {tool_name} 重试 {self.max_retries} 次后仍失败", "trace": trace}

        # 达到最大步骤限制，返回最后结果
        logger.info(f"Reached max steps ({self.max_steps})")
        if final_response:
            logger.info(f"AGENT FINISH - Final Response: {final_response}")
            logger.info("=" * 50)
            self.memory.add_ai_message(session_id, final_response)
            return {"response": final_response, "trace": trace}
        logger.info("=" * 50)
        return {"response": "达到最大步骤限制，停止处理。", "trace": trace}
