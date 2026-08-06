import json
import logging
import logging.handlers
import os
import re
from typing import Any, Dict, List, Optional

from backend.tools.registry import ToolRegistry

# 配置日志
logger = logging.getLogger(__name__)

# 创建日志目录
log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'logs')
os.makedirs(log_dir, exist_ok=True)

# 控制台处理器
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# 文件处理器（使用 RotatingFileHandler，单个文件最大 10MB，保留 5 个备份）
log_file = os.path.join(log_dir, 'llm_adapter.log')
file_handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5, encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# 添加处理器到根日志器（与 uvicorn 共存，不清除已有处理器）
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(console_handler)
root_logger.addHandler(file_handler)

# 模块级 logger 独立配置，不向上传播（避免重复日志）
logger.setLevel(logging.DEBUG)
logger.addHandler(file_handler)
logger.propagate = False

# 实现 LLM 适配器接口：
# - LLMAdapter: 抽象接口，定义,包含 plan/reflect/format_result

class LLMAdapter:
    def plan(
        self,
        message: str,
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
    ) -> Dict[str, Any]:
        """返回一个字典，
        示例：{"tool": "get_weather", "args": {"city": "上海"}}
        如果工具为None，适配器将在'response'中返回响应文本。
        """
        raise NotImplementedError()

    def reflect(
        self,
        message: str,
        error: Exception,
        previous_args: Dict[str, Any],
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
        tool_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """尝试生成新参数重试工具调用。若无建议更改，返回None。"""
        raise NotImplementedError()

    def format_result(self, tool_name: str, result: Any) -> str:
        raise NotImplementedError()

class MockLLMAdapter(LLMAdapter):
    # Very small heuristic-based planner for demo/tests.
    KNOWN_CITIES = {"上海", "北京", "重庆"}

    def plan(
        self,
        message: str,
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
    ) -> Dict[str, Any]:
        logger.info("=" * 50)
        logger.info("MOCK LLM PLAN REQUEST:")
        logger.info(f"Message: {message}")
        logger.info(f"Memory: {json.dumps(memory, ensure_ascii=False, default=str)}")
        
        msg = message.strip()
        # Multi-turn arithmetic that refers to last result
        m = re.search(r"乘以\s*(\d+)", msg) or re.search(r"multiply by\s*(\d+)", msg, re.I)
        if m:
            b = float(m.group(1))
            last = memory.get("last_result")
            if last is None:
                result = {"tool": None, "response": "没有可用的数值来进行计算。"}
                logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
                logger.info("=" * 50)
                return result
            
            # 从序列化后的字典或原始对象中提取数值
            if isinstance(last, dict):
                if "temp_c" in last:
                    a = float(last["temp_c"])
                elif "result" in last:
                    a = float(last["result"])
                else:
                    result = {"tool": None, "response": "没有可用的数值来进行计算。"}
                    logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
                    logger.info("=" * 50)
                    return result
            elif hasattr(last, "temp_c"):
                a = float(getattr(last, "temp_c"))
            elif hasattr(last, "result"):
                a = float(getattr(last, "result"))
            else:
                a = float(last)
            result = {"tool": "calculate", "args": {"a": a, "op": "*", "b": b}}
            logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
            logger.info("=" * 50)
            return result

        # Weather queries: look for known city names first
        for city in self.KNOWN_CITIES:
            if city in msg:
                result = {"tool": "get_weather", "args": {"city": city}}
                logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
                logger.info("=" * 50)
                return result

        # If message contains '今天' and some other text, send as city raw so tool can trigger reflection
        if "今天" in msg:
            # naive split: use whole message as city candidate
            result = {"tool": "get_weather", "args": {"city": msg}}
            logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
            logger.info("=" * 50)
            return result

        # Default: return the message as text response
        result = {"tool": None, "response": "抱歉，我不确定如何处理您的请求。"}
        logger.info(f"MOCK LLM RESPONSE: {json.dumps(result, ensure_ascii=False)}")
        logger.info("=" * 50)
        return result

    def reflect(
        self,
        message: str,
        error: Exception,
        previous_args: Dict[str, Any],
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
        tool_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        # If the error indicates city not found and previous city contains '今天', try dropping '今天'
        if isinstance(error, Exception):
            err_str = str(error)
            city = previous_args.get("city")
            if city and isinstance(city, str) and "今天" in city:
                new_city = city.replace("今天", "").strip()
                if new_city:
                    return {"city": new_city}
        return None

    def format_result(self, tool_name: str, result: Any) -> str:
        if tool_name == "get_weather":
            return f"{result.city} 今天 {result.temp_c}°C"
        if tool_name == "calculate":
            return f"{result.a} {result.op} {result.b} = {result.result}"
        return str(result)


# 真实 OpenAI 适配器：使用原生 Function Calling / Tool Calling API（openai ≥ 1.0）。
# 在未安装 openai 或未配置 API Key 时，会抛出带有说明的异常；测试仍可使用 MockLLMAdapter。
class OpenAIAdapter(LLMAdapter):
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """初始化真实适配器。
        api_key: 可选的 API Key；如果为 None，则从环境变量 OPENAI_API_KEY 读取。
        model: 可选的模型名（例如 'gpt-3.5-turbo'），默认从环境变量或使用 'gpt-3.5-turbo'.
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-3.5-turbo"

    def _require_openai(self):
        try:
            from openai import OpenAI
        except Exception as e:
            raise RuntimeError("openai 包不可用，请在虚拟环境中安装 openai 并配置 OPENAI_API_KEY") from e
        if not self.api_key:
            raise RuntimeError("未提供 OPENAI_API_KEY，请设置环境变量或在构造器中传入 api_key")
        # 新版 SDK（≥1.0）：通过 OpenAI 客户端实例调用，支持自定义 base_url
        base_url = os.environ.get("OPENAI_BASE_URL")
        client_kwargs = {"api_key": self.api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        return OpenAI(**client_kwargs)

    def _build_openai_tools(self, tools: Optional["ToolRegistry"]) -> List[Dict[str, Any]]:
        """将 ToolRegistry 的工具描述转换为 OpenAI Function Calling 的 tools 参数格式。"""
        if tools is None:
            return []
        openai_tools: List[Dict[str, Any]] = []
        for spec in tools.describe_tools():
            params = spec.get("parameters", {}) or {}
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec.get("description", ""),
                    "parameters": {
                        "type": "object",
                        "properties": params,
                        "required": list(params.keys()),
                    },
                },
            })
        return openai_tools

    def _build_single_tool(self, tools: Optional["ToolRegistry"], tool_name: Optional[str]) -> List[Dict[str, Any]]:
        """构造单个工具的 OpenAI tools 参数（用于 reflect 强制调用特定工具）。"""
        if tools is None or not tool_name:
            return []
        spec = tools.describe_tool(tool_name)
        if not spec:
            return []
        params = spec.get("parameters", {}) or {}
        return [{
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "parameters": {
                    "type": "object",
                    "properties": params,
                    "required": list(params.keys()),
                },
            },
        }]

    def plan(
        self,
        message: str,
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
    ) -> Dict[str, Any]:
        """使用原生 Function Calling 获取下一步计划。
        返回 {"tool": 工具名, "args": {...}} 或 {"tool": None, "response": "文本回复"}。
        调用失败或解析异常时回退到 MockLLMAdapter，保证无 API Key 的测试仍可运行。
        """
        try:
            client = self._require_openai()
            openai_tools = self._build_openai_tools(tools)
            allowed_tools = tools.list_tools() if tools is not None else []
            sys_prompt = (
                "你是一个工具调用 Agent。根据用户消息与会话记忆，选择合适的工具调用，"
                "或直接以文本回复。若用户问题不匹配任何工具，请直接给出文本回答，不要调用工具。"
            )
            user_content = (
                f"用户消息: {message}\n"
                f"会话记忆: {json.dumps(memory, ensure_ascii=False, default=str)}"
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ]
            # 新版 SDK（≥1.0）+ 原生 Function Calling
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 512,
            }
            if openai_tools:
                kwargs["tools"] = openai_tools
                kwargs["tool_choice"] = "auto"

            # 打印发送给 LLM 的请求
            logger.info("=" * 50)
            logger.info("LLM PLAN REQUEST:")
            logger.info(f"Model: {self.model}")
            logger.info(f"Messages: {json.dumps(messages, ensure_ascii=False, indent=2)}")
            if openai_tools:
                logger.info(f"Tools: {json.dumps(openai_tools, ensure_ascii=False, indent=2)}")
            
            resp = client.chat.completions.create(**kwargs)
            
            # 打印 LLM 响应
            logger.info("LLM PLAN RESPONSE:")
            logger.info(f"Content: {resp.choices[0].message.content}")
            if resp.choices[0].message.tool_calls:
                for tool_call in resp.choices[0].message.tool_calls:
                    logger.info(f"Tool Call: {tool_call.function.name}")
                    logger.info(f"Tool Arguments: {tool_call.function.arguments}")
            logger.info("=" * 50)
            
            msg = resp.choices[0].message

            # 优先解析原生 tool_calls
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                call = tool_calls[0]
                tool_name = call.function.name
                if allowed_tools and tool_name not in allowed_tools:
                    raise ValueError(f"未知工具: {tool_name}")
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                return {"tool": tool_name, "args": args}

            # 无工具调用：返回文本响应
            return {"tool": None, "response": (msg.content or "").strip()}
        except Exception as e:
            # 任何异常均回退到 Mock，保证无 API Key 的测试仍可运行
            logger.error(f"LLM PLAN FAILED: {str(e)}")
            logger.info("Falling back to MockLLMAdapter")
            return MockLLMAdapter().plan(message, memory, trace, tools=tools)

    def reflect(
        self,
        message: str,
        error: Exception,
        previous_args: Dict[str, Any],
        memory: Dict[str, Any],
        trace,
        tools: Optional["ToolRegistry"] = None,
        tool_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """使用原生 Function Calling 强制调用失败工具以生成修正参数。
        通过 tool_choice 指定工具，LLM 必须返回该工具的 tool_call。
        返回新的 args 字典；若无法修正则返回 None。
        """
        try:
            client = self._require_openai()
            openai_tools = self._build_single_tool(tools, tool_name)
            sys_prompt = (
                "你是错误修正助手。工具调用失败，请基于错误信息和先前参数，"
                "通过 tool_call 返回修正后的参数。若确实无法修正，返回空对象 {}。"
            )
            user_content = (
                f"用户消息: {message}\n"
                f"失败工具: {tool_name or '未知'}\n"
                f"错误信息: {error}\n"
                f"先前参数: {json.dumps(previous_args, ensure_ascii=False)}"
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ]
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 256,
            }
            if openai_tools and tool_name:
                kwargs["tools"] = openai_tools
                # 强制模型调用指定的工具
                kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_name}}

            # 打印发送给 LLM 的请求
            logger.info("=" * 50)
            logger.info("LLM REFLECT REQUEST:")
            logger.info(f"Model: {self.model}")
            logger.info(f"Messages: {json.dumps(messages, ensure_ascii=False, indent=2)}")
            if openai_tools:
                logger.info(f"Tools: {json.dumps(openai_tools, ensure_ascii=False, indent=2)}")
            logger.info(f"Tool Choice: {kwargs.get('tool_choice', 'none')}")
            
            resp = client.chat.completions.create(**kwargs)
            
            # 打印 LLM 响应
            logger.info("LLM REFLECT RESPONSE:")
            logger.info(f"Content: {resp.choices[0].message.content}")
            if resp.choices[0].message.tool_calls:
                for tool_call in resp.choices[0].message.tool_calls:
                    logger.info(f"Tool Call: {tool_call.function.name}")
                    logger.info(f"Tool Arguments: {tool_call.function.arguments}")
            logger.info("=" * 50)
            
            msg = resp.choices[0].message

            # 优先解析 tool_calls
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                call = tool_calls[0]
                try:
                    parsed = json.loads(call.function.arguments or "{}")
                    if isinstance(parsed, dict) and parsed:
                        return parsed
                    return None  # 空对象视为无法修正
                except Exception:
                    return None

            # 兜底：尝试从 content 解析 JSON
            content = (msg.content or "").strip()
            if not content or content.lower() in ("null", "none"):
                return None
            try:
                parsed = json.loads(content)
                return parsed if isinstance(parsed, dict) and parsed else None
            except Exception:
                return None
        except Exception as e:
            logger.error(f"LLM REFLECT FAILED: {str(e)}")
            return None

    def format_result(self, tool_name: str, result: Any) -> str:
        """对工具结果进行文本格式化，默认回退到 Mock 的实现。"""
        try:
            # 优先使用 Mock 的可读格式化
            return MockLLMAdapter().format_result(tool_name, result)
        except Exception:
            return str(result)
