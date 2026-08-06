# Tool-Use Agent Demo

基于 LangChain 与 FastAPI 的工具调用 Agent 示例项目，支持 SSE 流式输出与 React 调试前端。

## 目录

- [如何安装和运行](#如何安装和运行)
- [如何执行测试](#如何执行测试)
- [是否使用了真实 LLM](#是否使用了真实-llm)
- [项目结构](#项目结构)
- [已知限制](#已知限制)

---

## 如何安装和运行

### 1. 环境要求

- Python ≥ 3.9
- Node.js ≥ 18（仅前端需要）

### 2. 后端安装与运行

```bash
# 在项目根目录执行
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

在项目根目录创建 `.env` 文件，配置 OpenAI apikey（可选，未配置时自动降级为 MockLLMAdapter）：

```env
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL=gpt-3.5-turbo
OPENAI_BASE_URL=https://api.openai.com/v1
```

启动后端服务（默认监听 `http://localhost:8000`）：

```bash
uvicorn backend.api:app --reload
```

主要接口：

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/chat` | 一次性返回完整响应（含 trace） |
| POST | `/chat/stream` | SSE 流式响应，逐条推送 `attempt` / `response` / `error` 事件 |

### 3. 前端安装与运行

```bash
cd frontend
npm install
npm run dev
```

默认启动在 `http://localhost:5173`，已通过 Vite 代理将 `/chat` 请求转发到后端 `http://localhost:8000`。

---

## 如何执行测试

项目使用 `pytest` 作为测试框架，共 140 个测试用例，覆盖 memory、trace、tools、registry、llm adapter、agent、langchain agent、api 共 8 个模块。

```bash
# 在项目根目录执行（需先激活虚拟环境）
pytest -v
```

期望输出：

```
========================= 140 passed in 0.88s =========================
```

测试文件位于 [tests/](/tool_use_agent_demo/tests) 目录下，每个测试文件对应一个后端模块：

| 测试文件 | 覆盖模块 | 说明 |
|----------|----------|------|
| [test_memory.py](/tool_use_agent_demo/tests/test_memory.py) | backend/memory.py | SessionMemory KV 存储、对话历史、降级策略 |
| [test_trace.py](/tool_use_agent_demo/tests/test_trace.py) | backend/trace.py | Trace / Attempt / ToolError 数据结构 |
| [test_registry.py](/tool_use_agent_demo/tests/test_registry.py) | backend/tools/registry.py | 工具注册、查询、ToolNotFound 错误 |
| [test_tools.py](/tool_use_agent_demo/tests/test_tools.py) | backend/tools/weather.py, calc.py | 天气与计算工具的集成 |
| [test_llm_adapter.py](/tool_use_agent_demo/tests/test_llm_adapter.py) | backend/llm/adapter.py | MockLLMAdapter 规划与反思逻辑 |
| [test_agent.py](/tool_use_agent_demo/tests/test_agent.py) | backend/agent.py | Agent 主流程与重试控制 |
| [test_langchain_agent.py](/tool_use_agent_demo/tests/test_langchain_agent.py) | backend/langchain_impl.py | LangChainAgent 错误场景 |
| [test_api.py](/tool_use_agent_demo/tests/test_api.py) | backend/api.py | FastAPI 端点与 SSE 流 |

---

## 是否使用了真实 LLM

**项目同时支持真实 LLM 与 Mock，按环境变量自动切换。**

切换逻辑位于 [backend/api.py](/tool_use_agent_demo/backend/api.py#L38-L41)：

```python
if os.environ.get("OPENAI_API_KEY"):
    llm_adapter = OpenAIAdapter()
else:
    llm_adapter = MockLLMAdapter()
```

| 模式 | 触发条件 | 说明 |
|------|----------|------|
| 真实 LLM | 已设置 `OPENAI_API_KEY` 环境变量 | 调用 OpenAI ChatCompletion 接口，模型默认 `gpt-3.5-turbo`，要求返回 JSON 结构化计划 |
| Mock LLM | 未设置 `OPENAI_API_KEY` | 基于正则匹配的启发式规划器，仅识别已知城市（上海/北京/重庆）与算术表达式，用于离线开发与测试 |

- 真实 LLM 适配器 [OpenAIAdapter](/tool_use_agent_demo/backend/llm/adapter.py#L112) 在解析失败或调用异常时会自动回退到 `MockLLMAdapter`，保证服务可用性。
- **测试套件 100% 使用 MockLLMAdapter**，不会产生真实 API 调用与费用。

---

## 项目结构

```
tool_use_agent_demo/
├── backend/                       # 后端：Agent + LLM + Tools + API
│   ├── llm/
│   │   └── adapter.py             # LLMAdapter 接口、MockLLMAdapter、OpenAIAdapter
│   ├── tools/
│   │   ├── registry.py            # ToolRegistry：工具注册与统一调用
│   │   ├── weather.py             # 天气查询工具（含 ToolError 重试示例）
│   │   └── calc.py                # 四则运算计算工具
│   ├── agent.py                   # 经典 Agent：plan -> 工具调用 -> reflect -> 重试
│   ├── langchain_impl.py          # LangChainAgent：基于 LangChain 的实现
│   ├── memory.py                  # 基于 InMemoryChatMessageHistory 的会话内存
│   ├── trace.py                   # Trace/Attempt/ToolError 数据结构
│   └── api.py                     # FastAPI 入口，提供 /chat 与 /chat/stream
├── frontend/                      # 前端：React + Vite SSE 调试界面
│   ├── src/
│   │   ├── components/
│   │   │   ├── ChatPanel.jsx      # 聊天面板
│   │   │   ├── SessionBar.jsx     # 会话切换栏
│   │   │   └── TracePanel.jsx     # Trace 调用链展示
│   │   ├── App.jsx                # 应用根组件
│   │   ├── api.js                 # SSE 客户端封装
│   │   └── main.jsx               # 入口
│   ├── index.html
│   ├── vite.config.js             # Vite 配置（含 /chat 代理）
│   └── package.json
├── tests/                         # pytest 单元测试（140 用例）
│   ├── test_memory.py
│   ├── test_trace.py
│   ├── test_registry.py
│   ├── test_tools.py
│   ├── test_llm_adapter.py
│   ├── test_agent.py
│   ├── test_langchain_agent.py
│   └── test_api.py
├── docs/
│   └── TECH_SPEC.md               # 技术规格说明
├── .env                           # 环境变量（已在 .gitignore 中忽略）
├── .gitignore
├── requirements.txt               # Python 依赖
└── README.md
```

---

## 已知限制

1. **内存存储不持久化**
   - `SessionMemory` 基于 `InMemoryChatMessageHistory` 与字典，服务重启后会话历史与 `last_result` 全部丢失，不适用于生产环境。

2. **MockLLMAdapter 能力有限**
   - 仅识别上海、北京、重庆三个城市与「乘以 N」形式的算术表达式；其他自然语言输入会回退为固定回复，无法体现真实 LLM 的理解能力。

3. **单进程 SSE 实现**
   - `/chat/stream` 通过 `threading.Thread` + `queue.Queue` 实现，未使用异步任务框架；高并发场景下线程开销显著，且无法跨多 worker 共享会话状态。

4. **CORS 完全开放**
   - [api.py](/tool_use_agent_demo/backend/api.py#L29-L35) 中 `allow_origins=["*"]`，仅适合本地调试，生产部署需收紧为白名单域名。

5. **工具集固定且硬编码**
   - 仅注册 `get_weather` 与 `calculate` 两个工具，且在 [api.py](/tool_use_agent_demo/backend/api.py#L43-L45) 启动时硬编码注册；不支持运行时动态加载或配置化。

6. **前端无持久化与多会话管理**
   - 刷新页面后会话 ID 与历史丢失；`SessionBar` 仅在内存中维护会话列表，不与后端同步。

7. **错误处理以字符串形式返回**
   - `ToolError` 与未知异常最终被序列化为字符串塞入 trace，前端无法基于结构化错误码做差异化处理。
