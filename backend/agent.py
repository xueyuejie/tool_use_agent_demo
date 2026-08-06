# agent.py：简单 Agent 实现（LangChain 不可用时的回退）
# 支持：plan -> 工具调用 -> 反思 -> 重试 的经典流程
from typing import Any, Dict, Optional

from backend.llm.adapter import LLMAdapter
from backend.tools.registry import ToolRegistry, ToolNotFound
from backend.memory import SessionMemory
from backend.trace import Trace, Attempt, ToolError


class Agent:
    def __init__(self, llm: LLMAdapter, tools: ToolRegistry, memory: SessionMemory, max_steps: int = 10, max_retries: int = 2):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.max_steps = max_steps
        self.max_retries = max_retries

    def chat(self, session_id: str, message: str) -> Dict[str, Any]:
        trace = Trace()
        steps = 0
        last_plan = None

        while steps < self.max_steps:
            steps += 1
            plan = self.llm.plan(message, self.memory.get_store(session_id), trace, tools=self.tools)
            last_plan = plan
            if plan.get("tool") is None:
                # Direct text response
                response = plan.get("response") or ""
                return {"response": response, "trace": trace}

            tool_name = plan["tool"]
            args = plan.get("args", {})

            # attempt loop with per-tool retries, but avoid repeating same failing call without change
            attempts = 0
            seen_arg_versions = set()
            while attempts <= self.max_retries:
                attempts += 1
                arg_signature = str(sorted(args.items()))
                if arg_signature in seen_arg_versions and attempts > 1:
                    # No-change repeat detected: stop retrying this tool
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error="repeated identical attempt"))
                    return {"response": f"停止，因为没有可行的变更。最后错误: 重复相同调用", "trace": trace}
                seen_arg_versions.add(arg_signature)
                try:
                    result = self.tools.run(tool_name, **args)
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=True, result=result, error=None))
                    # store last result in memory for multi-turn
                    self.memory.set(session_id, "last_result", result if not isinstance(result, (int, float, str)) else result)
                    response_text = self.llm.format_result(tool_name, result)
                    return {"response": response_text, "trace": trace}
                except ToolError as te:
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error=str(te)))
                    if not te.retryable:
                        return {"response": f"不可重试的工具错误: {te.message}", "trace": trace}
                    # try reflection to get new args
                    new_args = self.llm.reflect(
                        message,
                        te,
                        args,
                        self.memory.get_store(session_id),
                        trace,
                        tools=self.tools,
                        tool_name=tool_name,
                    )
                    if not new_args:
                        # no suggestion to change args
                        if attempts > self.max_retries:
                            return {"response": f"工具失败，且没有可用修正: {te.message}", "trace": trace}
                        continue
                    # apply suggested changes (merge)
                    merged = dict(args)
                    merged.update(new_args)
                    # if merged changed, continue with merged
                    if merged == args:
                        # nothing changed
                        return {"response": f"反思未能改进参数: {te.message}", "trace": trace}
                    args = merged
                    # continue attempts with new args
                except ToolNotFound:
                    return {"response": f"工具未找到: {tool_name}", "trace": trace}
                except Exception as e:
                    # treat unexpected errors as non-retryable
                    trace.add_attempt(Attempt(tool=tool_name, args=args, success=False, result=None, error=str(e)))
                    return {"response": f"工具执行出现未预料错误: {e}", "trace": trace}

        return {"response": "达到最大步骤限制，停止处理。", "trace": trace}
