# LangChain 与 OpenAI SDK 的区别

## 一句话区别

| | OpenAI SDK | LangChain |
|------|-----------|-----------|
| 干什么 | **调用大模型** | **在模型外面搭脚手架** |
| 类比 | 拨号打电话 | 整个公司的电话系统 |

---

## OpenAI SDK：让你和模型对话

```python
from openai import OpenAI

client = OpenAI(base_url="...", api_key="...")

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "你好"}]
)
```

它只做一件事：**把请求发给模型，把回复拿回来**。至于 Agent Loop、工具执行、RAG、多 Agent 协作——这些你自己写。

---

## LangChain：帮你写 Agent 周边的一切

LangChain 不管模型调用本身（它底层还是调 OpenAI SDK 或 Anthropic SDK），它管的是：

| 组件 | 你手写的 vs LangChain 替你做的 |
|------|---------------------------|
| Prompt 模板 | 手拼字符串 | `ChatPromptTemplate` — 占位符、历史消息自动管理 |
| Chain | 自己写串联逻辑 | `chain1 \| chain2 \| chain3` — 管道拼接 |
| 工具调用循环 | 手写 `for turn... if tool_calls` | `AgentExecutor` — 内置 Loop |
| RAG | 手写 `retrieve()` + `generate()` | `RetrievalQA` — 检索+生成一体 |
| 多 Agent | 手写复杂的协作逻辑 | `StateGraph` 把 Agent 协作画成流程图 |

**01-04 脚本里手写的所有东西，LangChain 都有现成的封装。**

---

## LangGraph 是 LangChain 里最重要的部分

```python
# 手写 Agent Loop（核心逻辑 30 行）
for turn in range(5):
    response = client.chat...create(messages=messages, tools=TOOLS)
    if response.tool_calls:
        execute... append... continue
    else:
        return response.content

# LangGraph 版（3 个概念，结构清晰）
workflow = StateGraph(State)
workflow.add_node("call_model", call_model)
workflow.add_node("tool_node", tool_node)
workflow.add_conditional_edges("call_model", should_continue)
```

本质完全一样，但 LangGraph 让你**用图的方式思考**——当逻辑变复杂（条件分支、并行、循环嵌套），手写的 `if/for` 会变成一坨意大利面，图的结构再复杂也能看清楚。

---

## 05 脚本报错的教训

```
04 脚本：全程 OpenAI SDK（纯 dict）→ ✅ 丝滑
05 脚本初版：混用 LangChain 消息类型 + OpenAI SDK → 💥 互相不认
05 重写后：全程纯 dict，LangGraph 只管流程不碰消息格式 → ✅
```

**LangChain 和 OpenAI SDK 各管各的，直接对接会打架。** 要么在中间写转换层（之前的 `_to_openai_messages()`），要么干脆不用 LangChain 的消息类型，只借 LangGraph 的「图」来管流程——这就是 05 最终版的做法。

---

## LangChain 不管"怎么调模型"，只管"什么时候调、调完怎么处理"

```
代码的层级：

┌─────────────────────────────────────┐
│ LangGraph                           │  ← 管流程：Node→Node，循环，条件分支
│   └─ StateGraph, Node, Edge         │
├─────────────────────────────────────┤
│ 谁真正去调用模型？                    │
│                                     │
│ 方案 A：OpenAI SDK（05 用的）        │  ← 管通信：HTTP 请求，API Key
│ 方案 B：LangChain 的 ChatOpenAI      │  ← 也是管通信，但包了一层
│                                     │
│ 底层都是 HTTPS → api.deepseek.com   │
└─────────────────────────────────────┘
```

**LangChain 没有自己的"模型调用引擎"**，它只是给 OpenAI SDK / Anthropic SDK 穿了件衣服。

---

## 两种写法对比

### 方案 A：OpenAI SDK 直接调（05 用的）

```python
from openai import OpenAI

client = OpenAI(base_url="...", api_key="...")

def call_model(state):
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=state["messages"],
        tools=TOOLS,
    )
    # OpenAI SDK 直接处理 HTTP 请求，返回 ChatCompletionMessage 对象
```

### 方案 B：「纯 LangChain」写 —— ChatOpenAI 包了一层

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
)

def call_model(state):
    response = model.bind_tools(TOOLS).invoke(state["messages"])
    # LangChain 内部还是调了 OpenAI SDK，返回 AIMessage 对象
```

### `ChatOpenAI` 和 `OpenAI` 的本质区别

```python
# OpenAI SDK：返回 OpenAI 格式的对象
response = client.chat.completions.create(...)
response.choices[0].message  # ← ChatCompletionMessage 对象

# LangChain 的 ChatOpenAI：返回 LangChain 格式的对象
response = model.invoke(...)
# response 是 AIMessage 对象  ← LangChain 自己封装的类型
```

就是封了一层，把 OpenAI 的回复包装成 LangChain 自己的类型。如果用 `ChatOpenAI`，之前的类型转换问题可能就不存在——因为进出的都是 LangChain 类型。

---

## 05 为什么用方案 A 而不是方案 B

因为学 LangGraph 的核心是 **State + Node + Edge** 这三个概念，和用哪个 SDK 调模型无关。方案 A 少一个 `langchain_openai` 依赖，少一个概念，更容易看清楚 LangGraph 本身在干什么。

等 StateGraph 这个核心概念熟了，切换成 `ChatOpenAI` 就是改几行代码的事。

---

## 一句话总结

> **LangChain/LangGraph 是流程引擎，OpenAI SDK 是通信协议。**
>
> 流程引擎不管通信细节，通信协议不管流程控制。05 里两者都有了——LangGraph 管流程，OpenAI SDK 管通信。
