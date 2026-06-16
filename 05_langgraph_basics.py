"""
第五个脚本：LangGraph 重写 Agent — 框架版 vs 手写版
====================================================
目标：用 LangGraph 重写 02_tool_calling.py，让你看到框架和手写的对应关系。

02 手写版的核心结构                05 LangGraph 版的核心结构
────────────────────────────      ────────────────────────────
messages 列表                   State（TypedDict，装 messages）
run_agent 函数                   Graph（Node + Edge 组成的流程）
for turn in range(5)            graph 自动循环
if tool_calls: ... else: ...    Conditional Edge（条件边）
execute_tool()                  tool_node

LangGraph 的三个核心概念：
  1. State  — 数据（"图在跑的时候，数据存在哪？"）
  2. Node   — 动作（"每一步做什么？"）
  3. Edge   — 路由（"做完这一步，下一步去哪？"）
"""

import os
import json
import operator
from typing import Annotated, Literal

from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

# ============================================================
# 第 0 步：创建 DeepSeek 客户端
# ============================================================

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ============================================================
# 第 1 步：定义工具（和之前完全一样）
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的实时天气信息。当用户询问某个城市的天气、温度、是否下雨时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名，例如：杭州、北京、上海"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算。当用户需要算数学题、做加减乘除、求百分比等数学运算时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如：127 * 36"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

# ============================================================
# 第 2 步：工具执行函数（和之前完全一样）
# ============================================================

def execute_tool(tool_name: str, arguments: dict) -> str:
    """真正执行工具调用，返回结果字符串"""
    if tool_name == "get_weather":
        city = arguments.get("city", "未知城市")
        weather_data = {
            "杭州": "多云转晴，温度 18-28°C，东北风 2-3 级",
            "北京": "晴，温度 22-35°C，南风 1-2 级",
            "上海": "小雨，温度 20-26°C，东风 3-4 级",
            "深圳": "雷阵雨，温度 25-32°C，西南风 2-3 级",
        }
        return weather_data.get(city, f"{city}：晴，温度 15-25°C")

    elif tool_name == "calculate":
        expression = arguments.get("expression", "")
        try:
            result = eval(expression)
            return f"计算结果：{expression} = {result}"
        except Exception as e:
            return f"计算错误：{e}"

    else:
        return f"错误：未知工具 {tool_name}"


# ============================================================
# 🔥 第 3 步：定义 State
# ============================================================
# 对照 02：messages = [...]
#
# operator.add 的意思是：
#   当 Node 返回 {"messages": [新消息]} 时，
#   直接把新消息列表拼接到旧列表后面。
#   → 等价于 messages.append(...)
#
# 注意：这里全程用普通 dict，不用 LangChain 的消息类型。
# {"role": "user", "content": "..."} 就是一条消息。

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # operator.add 比 add_messages 更朴素


# ============================================================
# 🔥 第 4 步：call_model Node
# ============================================================
# 对照 02：client.chat.completions.create(...)
#
# 因为 state["messages"] 里存的就是 OpenAI 格式的普通 dict，
# 所以直接传给 API，零转换！

def call_model(state: AgentState):
    """调用模型"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=state["messages"],  # ← 直接传，因为已经是 OpenAI 格式
        tools=TOOLS,
    )

    # 把 OpenAI SDK 的回复转成普通 dict，方便后面处理
    assistant_msg = response.choices[0].message

    msg_dict = {"role": "assistant", "content": assistant_msg.content}

    # 如果有 tool_calls，把 OpenAI 的 ToolCall 对象转成 dict 存下来
    if assistant_msg.tool_calls:
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,  # 保留 JSON 字符串
                }
            }
            for tc in assistant_msg.tool_calls
        ]

    return {"messages": [msg_dict]}


# ============================================================
# 🔥 第 5 步：条件路由
# ============================================================
# 对照 02：if assistant_message.tool_calls:

def should_continue(state: AgentState) -> Literal["tool_node", END]:
    """模型要不要调工具？"""
    last_message = state["messages"][-1]

    # dict 格式：检查有没有 "tool_calls" 键
    if last_message.get("tool_calls"):
        return "tool_node"
    return END


# ============================================================
# 🔥 第 6 步：tool_node — 执行工具
# ============================================================
# 对照 02：for tool_call in ... execute_tool() ... messages.append(ToolMessage)

def tool_node(state: AgentState):
    """执行工具调用"""
    last_message = state["messages"][-1]
    results = []

    for tc in last_message["tool_calls"]:
        tool_name = tc["function"]["name"]
        arguments = json.loads(tc["function"]["arguments"])  # JSON 字符串 → dict

        print(f"   🔧 {tool_name}({arguments})")

        result_text = execute_tool(tool_name, arguments)

        # 返回 tool 消息（普通 dict）
        results.append({
            "role": "tool",
            "content": result_text,
            "tool_call_id": tc["id"]
        })

    return {"messages": results}


# ============================================================
# 🔥 第 7 步：搭图
# ============================================================

workflow = StateGraph(AgentState)

workflow.add_node("call_model", call_model)
workflow.add_node("tool_node", tool_node)

workflow.add_edge(START, "call_model")
workflow.add_conditional_edges("call_model", should_continue)
workflow.add_edge("tool_node", "call_model")

graph = workflow.compile()


# ============================================================
# 🔥 对照关系
# ============================================================
#
# 你手写 02 做的事：              LangGraph 里对应的事：
# ──────────────────────         ──────────────────────
# messages = [sys, user]        → graph.invoke({"messages": [...]})
# for turn in range(5):         → graph 自动循环
# client.chat.completions...    → call_model Node
# if tool_calls:                → should_continue() 条件边
#   for tool_call in ...:       → tool_node Node 里的 for 循环
#     execute_tool()             → execute_tool()
#   messages.append(ToolResult)  → operator.add 自动拼接
#   continue                     → Edge: tool_node → call_model
# else: return                   → END

# ============================================================
# 第 8 步：测试
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph 版 Agent — 核心亮点")
    print("=" * 60)
    print()
    print("全程用普通 dict 存消息，零转换。")
    print("operator.add 替代 add_messages，零类型依赖。")
    print()

    # 场景 1：单工具
    print("=" * 60)
    print("场景 1：需要工具")
    print("=" * 60)
    result = graph.invoke({
        "messages": [
            {"role": "system", "content": "你是一个助手。问天气调 get_weather，计算调 calculate。"},
            {"role": "user", "content": "杭州今天天气怎么样？"}
        ]
    })
    print(f"🤖 {result['messages'][-1]['content']}")

    print()

    # 场景 2：不需要工具
    print("=" * 60)
    print("场景 2：不需要工具")
    print("=" * 60)
    result = graph.invoke({
        "messages": [
            {"role": "system", "content": "你是一个助手。问天气调 get_weather，计算调 calculate。"},
            {"role": "user", "content": "你好，介绍一下你自己。"}
        ]
    })
    print(f"🤖 {result['messages'][-1]['content']}")

    print()

    # 场景 3：多工具并行
    print("=" * 60)
    print("场景 3：多工具并行调用")
    print("=" * 60)
    result = graph.invoke({
        "messages": [
            {"role": "system", "content": "你是一个助手。问天气调 get_weather，计算调 calculate。"},
            {"role": "user", "content": "杭州天气怎么样？另外帮我算 156 * 23。"}
        ]
    })
    print(f"🤖 {result['messages'][-1]['content']}")
