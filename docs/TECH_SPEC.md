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
│   ├── memory.py           # 会话内存（LangChain InMemoryChatMessageHistory）
│   ├── trace.py            # Trace / Attempt / ToolError
│   ├── llm/
│   │   └── adapter.py      # LLMAdapter / MockLLMAdapter / OpenAIAdapter
│   └── tools/
│       ├── registry.py     # 工具注册与 Schema 描述
│       ├── weather.py      # 天气查询工具
│       └── calc.py         # 四则运算工具
├── tests/
│   ├── __init__.py
│   ├── test_agent.py           # Agent 回退实现测试（13 用例）
│   ├── test_api.py             # FastAPI 接口测试（22 用例）
│   ├── test_langchain_agent.py # LangChainAgent 测试（19 用例）
│   ├── test_llm_adapter.py     # LLM 适配器测试（18 用例）
│   ├── test_memory.py          # SessionMemory 测试（22 用例）
│   ├── test_registry.py        # ToolRegistry 测试（16 用例）
│   ├── test_tools.py           # WeatherTool / CalcTool 测试（18 用例）
│   └── test_trace.py           # Trace / Attempt / ToolError 测试（12 用例）
├── .env                   # 环境变量（API Key 等）
├── .gitignore
├── requirements.txt
└── docs/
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

**OpenAIAdapter 工具感知（原生 Function Calling）：**

- `plan()` 将 `ToolRegistry.describe_tools()` 转换为 OpenAI `tools` 参数（`type: "function"` 格式），通过 `tool_choice="auto"` 让模型自主决定是否调用工具
- 模型返回 `tool_calls` 时，从中解析工具名与 JSON 参数；无 `tool_calls` 时取 `content` 作为文本回复
- `reflect()` 通过 `tool_choice={"type": "function", "function": {"name": tool_name}}` 强制模型对失败工具生成修正参数
- 任何异常（无 API Key、网络错误、解析失败）均回退到 `MockLLMAdapter`

环境变量（见 `.env` 文件）：

- `OPENAI_API_KEY`：启用真实 LLM
- `OPENAI_MODEL`：模型名，默认 `gpt-3.5-turbo`
- `OPENAI_BASE_URL`：OpenAI 兼容接口地址，默认 `https://api.openai.com/v1`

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

基于 LangChain 的会话内存实现，采用双层存储设计：

| 存储层 | 实现 | 用途 |
|--------|------|------|
| 对话历史 | `langchain_core.chat_history.InMemoryChatMessageHistory` | 多轮对话消息（Human/AI/System） |
| KV 存储 | `Dict[session_id, Dict[key, value]]` | 工具执行结果、用户偏好等非对话数据 |

主要方法：

| 方法 | 说明 |
|------|------|
| `get(session_id, key, default)` | 从 KV 存储取值 |
| `set(session_id, key, value)` | 向 KV 存储写值 |
| `get_store(session_id)` | 返回完整上下文（KV + chat_history + messages） |
| `add_user_message(session_id, content)` | 添加用户消息 |
| `add_ai_message(session_id, content)` | 添加 AI 消息 |
| `add_system_message(session_id, content)` | 添加系统消息 |
| `get_messages(session_id)` | 获取对话消息列表 |
| `save_context(session_id, inputs, outputs)` | 保存一轮对话（LangChain 标准接口） |
| `clear(session_id)` | 清除会话所有数据 |

降级策略：LangChain 不可用时，回退为简易列表存储消息字符串。

### 6.6 Trace (`trace.py`)

| 类型 | 字段 | 说明 |
|------|------|------|
| `ToolError` | message, retryable, details | 工具层错误 |
| `Attempt` | tool, args, success, result, error | 单次调用记录 |
| `Trace` | attempts[] | 完整调用链 |

---

## 7. API 接口

### 7.1 同步对话

```
POST /chat
Content-Type: application/json

{"session_id": "s1", "message": "上海今天多少度？"}
```

响应：

```json
{
  "session_id": "s1",
  "response": "上海 今天 32.0°C",
  "trace": [
    {"tool": "get_weather", "args": {"city": "上海"}, "success": true, "result": {...}, "error": null}
  ]
}
```

### 7.2 流式对话 (SSE)

```
POST /chat/stream
```

事件类型：

| event | 说明 |
|-------|------|
| `status` | Agent 启动 |
| `attempt` | 每次工具调用尝试 |
| `response` | 最终结果 |
| `error` | 异常 |

启动服务：

```bash
uvicorn backend.api:app --reload
```

---

## 8. 多轮对话示例

```
用户: 上海今天多少度？
Agent: get_weather(city="上海") → 32.0°C，memory.last_result = WeatherResult

用户: 乘以 2 呢？
Agent: calculate(a=32.0, op="*", b=2) → 64.0
```

MockLLMAdapter 通过正则识别「乘以 N」并从 `last_result` 取数值。

---

## 9. 反思重试示例

```
用户: 重庆今天多少度?
Plan: get_weather(city="重庆今天多少度?")  → city not found (retryable)
Reflect: {"city": "重庆"}
Retry: get_weather(city="重庆") → 成功
```

---

## 10. 测试

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. pytest -q
```

共 140 个测试用例，覆盖 8 个模块：

| 测试文件 | 用例数 | 覆盖场景 |
|---------|--------|---------|
| `test_memory.py` | 22 | KV 存储、对话历史、多会话隔离、save_context、降级模式 |
| `test_trace.py` | 12 | ToolError / Attempt / Trace 的创建与查询 |
| `test_registry.py` | 16 | 工具注册/注销、运行、描述、Schema 提取 |
| `test_tools.py` | 18 | 天气查询、四则运算、BaseTool 集成 |
| `test_llm_adapter.py` | 18 | LLMAdapter 抽象接口、Mock 规划/反思/格式化 |
| `test_agent.py` | 13 | Agent 完整流程：直接响应、工具调用、错误处理、重试 |
| `test_langchain_agent.py` | 19 | LangChainAgent 工具缓存、进度回调、错误场景 |
| `test_api.py` | 22 | FastAPI 端点、SSE 格式化、序列化、请求验证 |

---

## 11. 扩展指南

### 新增工具

1. 实现函数或 `BaseTool` 子类
2. `ToolRegistry.register(name, tool)`
3. `describe_tools()` 自动暴露给 OpenAIAdapter

### 替换 LLM

实现 `LLMAdapter` 三个方法：

- `plan(message, memory, trace, tools)`
- `reflect(message, error, previous_args, memory, trace, tools, tool_name)`
- `format_result(tool_name, result)`

### 生产化建议

- SessionMemory 替换为 Redis / DB
- 增加工具参数 Schema 强校验
- OpenAI 已使用 Function Calling / Tool Calling 原生 API（`tool_calls` + `tool_choice`）
- 增加鉴权、限流、日志与监控
- Trace 持久化与可视化

---

## 12. 已知限制

- 会话记忆为进程内存储，重启丢失
- 单轮通常只执行一次工具后即返回（非 ReAct 多步链式）
- Mock 与 OpenAI 行为不一致，测试依赖 Mock 路径

---

## 13. 关键设计问题讨论

### 13.1 如何避免 Agent 无限反思和无限重试？除固定重试次数外的熔断条件

当前项目已实现两层硬性上限：`max_steps=10`（单轮规划步数）与 `max_retries=2`（单工具重试），以及「相同参数重复失败立即终止」的去重检测。但仅靠计数并不充分，补充以下熔断条件：

| 熔断条件 | 触发时机 | 实现思路 |
|---------|---------|---------|
| **参数指纹去重** | 同一工具的 `args` 哈希在 trace 中重复出现 | 维护 `seen_arg_signatures: set`，重复即终止。本项目已在 [agent.py](/tool_use_agent_demo/backend/agent.py#L42-L46) 实现 |
| **反思无变化检测** | `reflect()` 返回的 `new_args` 与原 `args` 合并后等价 | 比较合并前后的 `json.dumps(..., sort_keys=True)`，相等则立即返回错误。本项目已实现（[agent.py:77-79](/tool_use_agent_demo/backend/agent.py#L77-L79)） |
| **时间预算（wall-clock timeout）** | 单次 `chat()` 总耗时超过阈值（如 30s） | 用 `time.monotonic()` 记录起始时间，在 while 循环顶部检查，超时抛 `TimeoutError` |
| **Token 预算** | 累计 prompt + completion token 超过上限 | 在 LLMAdapter 中累计 `resp.usage.total_tokens`，超限终止 |
| **工具级错误率熔断** | 同一工具连续失败 N 次（跨会话） | 用进程级 `defaultdict(Counter)` 记录失败次数，触发后短期内拒绝该工具并直接返回降级响应 |
| **循环依赖检测** | plan 连续返回相同的 `(tool, args)` 组合 | 维护最近 K 次 plan 的哈希队列，命中即判定为循环 |
| **成本预算** | 单会话累计调用费用超过阈值 | 按 model 价格表 × token 数估算，超限终止 |
| **递归深度限制** | 工具内部触发子 Agent 调用 | 用 `contextvar` 维护调用栈深度，超过 N 层抛 `RecursionError` |

推荐组合策略：**时间预算 + 参数指纹去重 + 反思无变化检测**

---

### 13.2 提示词驱动的 Agent 如何提升稳定性

提示词驱动的本质痛点是：LLM 输出是非确定性的，JSON 解析失败、字段缺失、幻觉工具名、参数类型错误等问题频发。当前项目通过 `try/except + 回退 MockLLMAdapter` 兜底（[adapter.py:174-179](/tool_use_agent_demo/backend/llm/adapter.py#L174-L179)），但这只是最低保障。可从以下维度加固：

**输出约束层：**

| 手段 | 说明 | 当前项目状态 |
|------|------|------------|
| **JSON Schema 强校验** | 用 `pydantic` 定义 `PlanOutput` 模型，`PlanOutput.model_validate(parsed)` 失败即重试 | 未实现，目前仅检查 `tool` 字段存在 |
| **Function Calling / Tool Calling** | 使用 OpenAI 原生 `tools` 参数与 `tool_calls` 响应，避免手写 JSON 解析 | **已实现**（`_build_openai_tools` + `tool_choice`） |
| **Structured Output / JSON Mode** | 启用 `response_format={"type": "json_object"}` 强制合法 JSON | 未实现 |
| **Few-shot 示例** | 在 system prompt 中嵌入 2-3 个正确输入输出样例 | 未实现 |
| **格式重试** | 解析失败时将错误信息回灌给 LLM，要求修正（最多 1 次） | 未实现 |

**流程控制层：**

- **输出缓存**：对相同 `(message, memory_hash)` 的 plan 结果做 LRU 缓存，避免重复调用
- **并行采样 + 投票**：对关键决策并发请求 N 次，取多数一致结果（self-consistency）
- **校验门**：在 plan 返回后、工具执行前插入 `validate_plan(plan, tools)`，校验工具名、参数类型、必填字段，不通过则要求 LLM 重新规划
- **幂等保护**：对副作用工具（如发邮件、写库）在 plan 阶段附加 `idempotency_key`，重试时复用同一 key

**可观测性层：**

- 记录每次 LLM 调用的 `prompt / response / latency / tokens / parse_success`，用于离线分析失败模式
- 对 plan 解析失败率设置告警阈值（如 >5% 触发告警）
- Trace 中标记每步的「确定性来源」（LLM / Mock / 缓存），便于回溯

---

### 13.3 工具数量增长到几十上百个时的扩展策略

当前 `OpenAIAdapter.plan()` 将 `describe_tools()` 全量拼进 system prompt（[adapter.py:147-154](/tool_use_agent_demo/backend/llm/adapter.py#L147-L154)）。工具数达到几十个时会出现三个问题：① prompt 过长导致 token 浪费与上下文稀释；② LLM 工具选择准确率下降；③ 工具间语义冲突增加。建议按以下递进策略处理：

**1. 工具检索（Tool Retrieval）——推荐首选**

将工具描述离线 embedding 入库，运行时按用户消息检索 Top-K（如 5-10 个）相关工具再注入 prompt：

```
用户消息 → embedding → 向量检索（FAISS / Chroma）→ Top-K 工具 → plan prompt
```

- 工具描述用 `name + description + parameters summary` 拼接后 embedding
- 检索结果作为 `tools` 参数的子集传给 LLM
- 优势：token 消耗 O(K) 而非 O(N)，准确率反而提升

**2. 工具路由（Tool Router / Two-stage Plan）**

引入轻量级分类器（小模型或规则）先预测工具类别，再在子集内精细规划：

```
用户消息 → Router（分类到 "weather" / "math" / "search"）→ 对应工具子集 → LLM plan
```

- Router 可用更便宜的模型（如 `gpt-3.5-turbo`）或本地分类器
- 类别间工具不交叉，避免语义冲突

**3. 工具分组与层级命名**

- 用命名空间组织：`weather.get`、`weather.forecast`、`calc.arithmetic`、`calc.currency`
- LLM 先选命名空间，再在空间内选具体工具
- 降低 prompt 中工具描述的重复度

**4. 原生 Function Calling + 工具分页**

OpenAI 的 `tools` 参数本身支持传入较多工具，但仍受 token 限制。可结合 retrieval 只传 Top-K 的完整 schema 给模型。

**5. 工具注册表元数据增强**

在 `ToolRegistry.describe_tools()` 中为每个工具增加 `tags`、`examples`、`cost` 字段，辅助检索与排序：

```python
{
  "name": "get_weather",
  "description": "查询城市当前天气",
  "tags": ["weather", "city", "temperature"],
  "examples": ["上海今天多少度", "北京天气"],
  "cost": "low"  # 调用代价
}
```

**6. 拆分为多个业务 Agent——架构级扩展方案**

当工具数量持续增长、业务域差异显著时，单一 Agent 即使使用工具检索也会出现 prompt 膨胀与职责混淆。更彻底的方案是按业务域拆分为多个专职 Agent，通过一个路由 Agent（Router Agent / Orchestrator）协调调度。

**架构示意：**

```
                    ┌─────────────────────┐
                    │   Router Agent      │
                    │   (路由 / 编排)      │
                    └─────────┬───────────┘
                              │ 判断意图，分发到对应业务 Agent
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
    │ Weather     │  │ Calc        │  │ Search      │
    │ Agent       │  │ Agent       │  │ Agent       │
    ├─────────────┤  ├─────────────┤  ├─────────────┤
    │ get_weather │  │ calculate   │  │ web_search  │
    │ forecast    │  │ currency    │  │ file_search │
    │ air_quality │  │ unit_conv   │  │ rag_query   │
    └─────────────┘  └─────────────┘  └─────────────┘
```

**核心设计要点：**

| 设计点 | 说明 |
|--------|------|
| **Router Agent** | 轻量级分类 Agent，职责单一：分析用户意图 → 选择业务 Agent → 传递上下文。自身不持有工具，仅做路由决策 |
| **业务 Agent 独立性** | 每个业务 Agent 拥有独立的 `LLMAdapter` + `ToolRegistry` + `SessionMemory`，prompt、工具集、system role 各不相同，互不干扰 |
| **上下文传递** | Router 将用户消息 + 必要的会话摘要传递给业务 Agent；业务 Agent 执行完毕后返回结构化结果，由 Router 汇总回复用户 |
| **共享记忆层** | 各 Agent 的 KV 存储隔离，但通过 Router 维护一份共享的「跨域上下文」（如用户偏好、最近话题），业务 Agent 可按需读取 |
| **跨域协作** | 当用户请求涉及多个域（如「查上海天气并换算成华氏度」），Router 可串联 Weather Agent → Calc Agent，将前序 Agent 的输出作为后续 Agent 的输入 |

**与本项目现有架构的对应改造：**

当前项目以 `LangChainAgent` 为单一入口（[api.py:47](/tool_use_agent_demo/backend/api.py#L47)），拆分后需改造为：

```python
# 改造前：单一 Agent
_agent = LangChainAgent(llm=llm_adapter, tools=_tools, memory=_memory, ...)

# 改造后：Router + 业务 Agent
_weather_tools = ToolRegistry()
_weather_tools.register("get_weather", WeatherTool())
_weather_agent = LangChainAgent(name="weather", llm=llm_adapter, tools=_weather_tools, ...)

_calc_tools = ToolRegistry()
_calc_tools.register("calculate", CalcTool())
_calc_agent = LangChainAgent(name="calc", llm=llm_adapter, tools=_calc_tools, ...)

_router = RouterAgent(
    agents={"weather": _weather_agent, "calc": _calc_agent},
    llm=llm_adapter,
    memory=_shared_memory,
)
```

**Router Agent 的 plan 逻辑：**

Router 不使用 `tools` 参数，而是通过 system prompt 描述每个业务 Agent 的能力边界，要求 LLM 返回 JSON 路由决策：

```json
{"agent": "weather", "reason": "用户询问城市天气"}
```

或直接回复（无需委托任何业务 Agent）：

```json
{"agent": null, "response": "你好，有什么可以帮你的？"}
```

**Router Agent 的 reflect 逻辑：**

当业务 Agent 执行失败时，Router 可选择：
1. 将错误回传给同一业务 Agent 重试（携带错误上下文）
2. 切换到另一个业务 Agent（如天气查询失败后降级为搜索）
3. 直接向用户报告失败

**与前面策略的对比：**

| 策略 | 适用规模 | 改造幅度 | 隔离程度 | 跨域协作 |
|------|---------|---------|---------|---------|
| 工具检索 | 20-50 工具 | 小（仅改 plan） | 弱（共享 prompt） | 天然支持 |
| 工具路由 | 20-100 工具 | 中（加 Router 层） | 中（工具子集隔离） | 需显式串联 |
| **多 Agent 拆分** | 50+ 工具 / 多业务域 | 大（架构重构） | 强（独立 prompt + 记忆 + 工具） | Router 编排 |

**本项目落地建议**：当工具数 < 20 时维持现状；20-50 时优先实现「工具检索」方案；超过 50 或业务域差异显著时，采用多 Agent 拆分架构。

---

### 13.4 多轮记忆应保存什么？如何避免上下文无限增长与错误信息长期复用

**应保存什么：**

本项目 `SessionMemory` 的双层设计已给出合理框架（[memory.py](/tool_use_agent_demo/backend/memory.py)）：

| 存储层 | 内容 | 示例 |
|--------|------|------|
| 对话历史（chat_history） | 用户与 AI 的原始消息 | `HumanMessage("上海今天多少度")` + `AIMessage("上海 32°C")` |
| KV 存储 | 工具执行结果、中间状态、用户偏好 | `last_result=WeatherResult(...)`、`preferred_units="metric"` |

具体应保存：

- **结构化工具结果**：保留原始对象（如 `WeatherResult`），而非格式化后的字符串，便于后续轮次复用（如「乘以 2」场景，[agent.py:51](/tool_use_agent_demo/backend/agent.py#L51)）
- **用户长期偏好**：语言、单位、时区等跨会话稳定的属性
- **任务状态**：多步骤任务的进度（如「已完成步骤 1/3」）
- **澄清上下文**：指代消解所需的信息（如「他说的是上海」）

**不应保存：**

- 工具执行的完整中间错误堆栈（只保留错误类型与摘要）
- 已被反思修正的失败尝试的原始参数（避免误导后续规划）
- 与当前任务无关的闲聊内容

**避免上下文无限增长：**

| 策略 | 实现 |
|------|------|
| **滑动窗口** | 只保留最近 N 轮（如 6 条）原始消息，更早的总结为摘要 |
| **摘要压缩** | 当消息数超过阈值，调用 LLM 生成 summary 替换原始消息 |
| **Token 预算** | 用 tiktoken 精确计量，超限时从最旧消息开始淘汰 |
| **KV 过期机制** | 为 `last_result` 等设置 TTL（如 5 轮后失效），避免陈旧数据被误用 |
| **分层记忆** | 短期（当前会话）+ 中期（跨会话任务）+ 长期（用户画像），分别独立容量控制 |

**避免错误信息被长期复用：**

1. **失败标记隔离**：在 trace 中标记 `success=False` 的 attempt，`get_store()` 返回 memory 时过滤掉失败结果，只暴露成功结果
2. **反思后清除旧参数**：`reflect()` 生成新参数后，从 memory 中删除 `previous_args`，避免 LLM 在后续轮次引用已被否定的参数
3. **置信度衰减**：为 `last_result` 附加 `created_at` 时间戳，越久远的结果在注入 prompt 时附加「可能已过时」提示
4. **显式否定标记**：当用户说「不对，我说的是北京」时，主动清除 memory 中的旧城市假设，而非追加
5. **错误结果不写入 `last_result`**：本项目已实现——只有 `success=True` 的结果才写入（[agent.py:51](/tool_use_agent_demo/backend/agent.py#L51) 在 try 块成功路径内）

**本项目改进建议**：

- 在 `SessionMemory.get_store()` 中增加 `max_messages` 参数，超出时只返回最近 N 条
- 为 `last_result` 增加 `turn_index` 字段，超过 3 轮未引用则自动清除
- 在 `add_ai_message` 时区分「最终回复」与「中间错误回复」，后者标记为 `ephemeral=True` 不参与下一轮 plan

---