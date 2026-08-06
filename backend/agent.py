# agent.py：简单 Agent 实现（LangChain 不可用时的回退）
# 支持：plan -> 工具调用 -> 反思 -> 重试 的经典流程
from typing import Any, Dict, Optional

from backend.logger import get_agent_logger
from backend.llm.adapter import LLMAdapter
from backend.tools.registry import ToolRegistry, ToolNotFound
from backend.memory import SessionMemory
from backend.trace import Trace, Attempt, ToolError

# 使用统一日志工具
logger = get_agent_logger()

class Agent:
    def __init__(self, llm: LLMAdapter, tools: ToolRegistry, memory: SessionMemory, max_steps: int = 10, max_retries: int = 2):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.max_steps = max_steps
        self.max_retries = max_retries

    def chat(self, session_id: str, message: str) -> Dict[str, Any]:
        logger.info("=" * 50)
        logger.info(f"AGENT START - Session: {session_id}")
        logger.info(f"Message: {message}")
        
        trace = Trace()
        steps = 0
        last_plan = None
        final_response = None

        while steps < self.max_steps:
            steps += 1
            logger.info(f"--- Step {steps} ---")
            
            plan = self.llm.plan(message, self.memory.get_store(session_id), trace, tools=self.tools)
            last_plan = plan
            logger.info(f"Plan: {plan}")
            
            if plan.get("tool") is None:
                response = plan.get("response") or ""
                logger.info(f"AGENT FINISH - Response: {response}")
                logger.info("=" * 50)
                return {"response": response, "trace": trace}

            tool_name = plan["tool"]
            args = plan.get("args", {})
            logger.info(f"Calling tool: {tool_name} with args: {args}")

            attempts = 0
            seen_arg_versions = set()
            while attempts <= self.max_retries:
                attempts += 1
                arg_signature = str(sorted(args.items()))
                if arg_signature in seen_arg_versions and attempts > 1:
                    logger.warning(f"Repeated identical attempt for tool {tool_name}")
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error="repeated identical attempt"))
                    return {"response": f"停止，因为没有可行的变更。最后错误: 重复相同调用", "trace": trace}
                seen_arg_versions.add(arg_signature)
                try:
                    result = self.tools.run(tool_name, **args)
                    logger.info(f"Tool {tool_name} result: {result}")
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=True, result=result, error=None))
                    self.memory.set(session_id, "last_result", result if not isinstance(result, (int, float, str)) else result)
                    response_text = self.llm.format_result(tool_name, result)
                    logger.info(f"Formatted result: {response_text}")
                    self.memory.set(session_id, f"step_{steps}_result", result)
                    final_response = response_text
                    break
                except ToolError as te:
                    logger.warning(f"Tool error: {te.message} (retryable={te.retryable})")
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error=str(te)))
                    if not te.retryable:
                        logger.error(f"Non-retryable error: {te.message}")
                        return {"response": f"不可重试的工具错误: {te.message}", "trace": trace}
                    logger.info("Attempting reflection...")
                    new_args = self.llm.reflect(
                        message, te, args,
                        self.memory.get_store(session_id),
                        trace,
                        tools=self.tools,
                        tool_name=tool_name,
                    )
                    if not new_args:
                        logger.warning("No new args from reflection")
                        if attempts > self.max_retries:
                            return {"response": f"工具失败，且没有可用修正: {te.message}", "trace": trace}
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
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error=str(e)))
                    return {"response": f"工具执行出现未预料错误: {e}", "trace": trace}

        logger.info(f"Reached max steps ({self.max_steps})")
        if final_response:
            logger.info(f"AGENT FINISH - Final Response: {final_response}")
            logger.info("=" * 50)
            return {"response": final_response, "trace": trace}
        logger.info("=" * 50)
        return {"response": "达到最大步骤限制，停止处理。", "trace": trace}
