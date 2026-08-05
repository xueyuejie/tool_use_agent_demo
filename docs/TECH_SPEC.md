# Tool Use Agent 技术文档

## 1. 项目概述

接收用户输入，由 LLM 规划工具调用，执行注册工具，在失败时进行反思并重试，同时记录完整执行 Trace，并支持多轮会话记忆。

核心能力：

- 用户输入文字 → 工具选择与参数生成（Plan）
- 工具执行与结构化结果返回
- 可重试错误的反思修正（Reflect）
- 执行过程 Trace 记录
- 多轮上下文记忆（如上一轮计算结果）
- HTTP API（同步 + SSE 流式）
---

## 2. 技术栈

| 类别 | 技术 | 用途 |
|------|------|------|
| Agent 框架 | LangChain / langchain-core | 工具抽象（`BaseTool`、`StructuredTool`）、`tool.invoke()` |
| LLM | OpenAI API / Mock 适配器 | 规划、反思、结果格式化 |
| Web 服务 | FastAPI + Uvicorn | REST / SSE 接口 |
| 数据校验 | Pydantic | 工具参数 Schema、API 请求体 |
| 测试 | pytest | 单元与集成测试 |
| 语言 | Python 3.9+ | 后端实现 |

依赖见 `requirements.txt`：

```
langchain
langchain-core
openai
fastapi
uvicorn
pytest
```

---

## 3. 系统架构

### 3.1 分层结构

```
┌─────────────────────────────────────────────────────────┐
│                    API 层 (FastAPI)                      │
│         POST /chat  │  POST /chat/stream (SSE)          │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│              Agent 层 (LangChainAgent)                   │
│   plan → tool invoke → reflect/retry → format → memory   │
└──────┬───────────────────────┬──────────────────────────┘
       │                       │
┌──────▼──────┐         ┌──────▼──────┐         ┌──────────┐
│ LLMAdapter  │         │ ToolRegistry │         │ Session  │
│ plan/reflect│         │ + BaseTool   │         │ Memory   │
│ format      │         │              │         │ + Trace  │
└─────────────┘         └──────────────┘         └──────────┘
```

### 3.2 核心设计原则

1. **适配器模式**：LLM 调用与 Agent 解耦，便于 Mock / OpenAI 切换
2. **工具注册表**：统一注册、描述、执行工具，并向 LLM 暴露 Schema
3. **自定义编排循环**：使用 plan → execute → reflect 显式循环
4. **降级策略**：LangChain 不可用时回退到 `backend.agent.Agent`；OpenAI 失败时回退 Mock

---

## 4. 目录结构

```
tool_use_agent_demo/
├── backend/
│   ├── api.py              # FastAPI 入口，SSE 流式接口
│   ├── langchain_impl.py   # LangChain Agent 主实现
│   ├── agent.py            # 无 LangChain 时的回退 Agent
│   ├── memory.py           # 会话内存
│   ├── trace.py            # Trace / Attempt / ToolError
│   ├── llm/
│   │   └── adapter.py      # LLMAdapter / Mock / OpenAI
│   └── tools/
│       ├── registry.py     # 工具注册与 Schema 描述
│       ├── weather.py      # 天气查询工具
│       └── calc.py         # 四则运算工具
├── tests/
│   ├── test_langgraph_agent.py
│   └── test_api.py
├── requirements.txt
└── TECH_SPEC.md
```

---

## 5. Agent 执行流程

```mermaid
flowchart TD
    A[用户消息] --> B[LLM.plan]
    B --> C{tool 为 null?}
    C -->|是| D[直接返回 response]
    C -->|否| E[tool.invoke]
    E --> F{执行成功?}
    F -->|是| G[写入 memory.last_result]
    G --> H[LLM.format_result]
    H --> I[返回响应 + Trace]
    F -->|ToolError 且可重试| J[LLM.reflect]
    J --> K{参数有变化?}
    K -->|是| E
    K -->|否 / 超次数| L[返回错误]
    F -->|不可重试 / 未知错误| L
```

### 5.1 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_steps` | 10 | 单轮对话最大规划步数 |
| `max_retries` | 2 | 单工具最大重试次数 |
| 重复调用检测 | 开启 | 相同参数重复失败则终止 |

### 5.2 Plan 输出格式

LLM 返回 JSON：

```json
{"tool": "get_weather", "args": {"city": "上海"}}
```

或直接回复：

```json
{"tool": null, "response": "抱歉，我不确定如何处理您的请求。"}
```

---

## 6. 模块说明

### 6.1 LangChainAgent (`langchain_impl.py`)

主 Agent 实现：

- 将 `ToolRegistry` 中的工具解析为 `BaseTool` / `StructuredTool`

### 6.2 LLMAdapter (`llm/adapter.py`)

| 类 | 说明 |
|----|------|
| `LLMAdapter` | 抽象接口 |

**OpenAIAdapter 工具感知：**

- `plan()` 接收 `ToolRegistry`，将 `describe_tools()` 结果写入 system prompt
- 校验返回的 `tool` 名是否在 registry 中
- `reflect()` 注入失败工具的 name / description / parameters

环境变量：

- `OPENAI_API_KEY`：启用真实 LLM
- `OPENAI_MODEL`：模型名，默认 `gpt-3.5-turbo`

### 6.3 ToolRegistry (`tools/registry.py`)

```python
registry.register("get_weather", WeatherTool())
registry.register("calculate", CalculateTool())
```

能力：

- `list_tools()`：列出已注册工具名
- `describe_tools()`：导出 name / description / parameters（供 LLM 使用）
- `run(name, **kwargs)` / Agent 内 `invoke()`：执行工具

### 6.4 内置工具

| 工具名 | 类 | 功能 | 可重试错误 |
|--------|-----|------|-----------|
| `get_weather` | `WeatherTool` | 查询城市温度 | 城市名不存在 |
| `calculate` | `CalcTool` | 四则运算 +,-,*,/ | 除零、不支持运算符（不可重试）|

工具均继承 `langchain_core.tools.BaseTool`，使用 `create_schema_from_function` 自动生成参数 Schema。

### 6.5 SessionMemory (`memory.py`)


### 6.6 Trace (`trace.py`)

| 类型 | 字段 | 说明 |
|------|------|------|
| `ToolError` | message, retryable, details | 工具层错误 |
| `Attempt` | tool, args, success, result, error | 单次调用记录 |
| `Trace` | attempts[] | 完整调用链 |

---