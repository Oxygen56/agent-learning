"""
第三个脚本：多工具 Agent — 让模型学会"选择"
=============================================
上一个脚本里，模型只有 1 个工具（查天气）。
这个脚本给模型 3 个工具，核心学习点：

  1. 模型如何在多个工具中选择正确的那个？（靠 description）
  2. 模型能不能一次调用多个工具？（能！叫 parallel tool calls）
  3. 如果用户的问题不需要任何工具呢？（模型会直接回答）

Agent 的能力 = 可调用的工具数量 × 工具的质量
工具越多、描述越清晰，Agent 能做的事越多。
"""

import os
import json
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ============================================================
# 第 1 步：定义多个工具
# ============================================================
# 关键：每个工具的 description 必须写清楚"什么时候该用我"
# 模型完全靠 description 来决定用哪个工具！

TOOLS = [
    # --- 工具 1：查天气 ---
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
    # --- 工具 2：计算器 ---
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
                        "description": "数学表达式，例如：127 * 36、(100 + 50) * 0.8、2**10"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    # --- 工具 3：知识库搜索 ---
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "搜索内部知识库获取信息。当用户问关于公司制度、产品文档、技术规范等具体知识性问题时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词或问题，例如：年假制度、退款流程、API限流规则"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# ============================================================
# 第 2 步：实现每个工具的执行逻辑
# ============================================================

def execute_tool(tool_name: str, arguments: dict) -> str:
# ↑      ↑           ↑                ↑               ↑
#定义  函数名    第1个参数（字符串）  第2个参数（字典）   返回值类型是字符串
#                    ↑                ↑
#             表示"要调哪个工具"   表示"调工具时传的参数"
    """根据工具名分发到对应的执行函数"""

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
        expression = arguments.get("expression", "")  #
        try:     #"试一试，如果出错了别崩溃，走 except 那一路"
            # eval 在学习阶段可以用，生产环境要用安全的数学解析库
            result = eval(expression)
            return f"计算结果：{expression} = {result}"
        except Exception as e:    #e是临时定义的变量 报错了返回友好的错误信息，而不是程序炸掉。
            return f"计算错误：{e}"

    elif tool_name == "search_knowledge":
        query = arguments.get("query", "")
        # 模拟知识库（实际项目中这里会接向量数据库 / RAG）
        knowledge_base = {
            "年假": "入职满1年享5天年假，满3年享10天，满10年享15天。",
            "退款": "7天无理由退款，超过7天需提交工单审批，审批周期3个工作日。",
            "API": "API限流规则：免费用户60次/分钟，付费用户600次/分钟，超限返回429状态码。",
            "报销": "差旅报销需在出差结束后5个工作日内提交，需附发票原件。",
        }
        # 简单的关键词匹配（实际项目用向量相似度搜索）
        for key, value in knowledge_base.items():  #.items() 永远拆出两个东西：键在前，值在后；key, value是临时定义的变量名，承接键和值
            if key in query:
                return value
        return f"未找到与'{query}'相关的信息，建议联系人工客服。"

    else:
        return f"错误：未知工具 {tool_name}"


# ============================================================
# 第 3 步：Agent Loop（与上一个脚本相同，但现在能处理多工具）
# ============================================================
# 核心变化：assistant_message.tool_calls 可能包含多个工具调用！
# 模型可能说："我同时需要查天气 AND 做计算"

def run_agent(user_question: str):
    """多工具 Agent Loop"""
    messages = [ #创建一个对话历史列表  messages不是一成不变的——它会在循环里越变越长，每条新消息都会追加进去。这就是模型的"记忆"。
        {
            "role": "system",
            "content": (
                "你是一个智能助手，拥有以下能力：\n"
                "1. 查询城市天气（get_weather）\n"
                "2. 数学计算（calculate）\n"
                "3. 搜索知识库（search_knowledge）\n"
                "请根据用户的问题判断是否需要调用工具。"
                "如果需要多个工具，可以同时调用。"
                "如果不需要工具，直接回答即可。"
            )
        },
        {"role": "user", "content": user_question}
    ]

    print(f"\n👤 用户：{user_question}")
    print("-" * 50)

    # 最多循环 5 次，防止无限循环
    for turn in range(5):#range(5) 产生 0, 1, 2, 3, 4，等于说："最多循环 5 次"
         # --- 发送请求 ---
        response = client.chat.completions.create(  # ①调用SDK的方法  这里是一次网络请求，不是本地计算   response是模型回复的包裹
            model="deepseek-chat",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            # tool_choice 参数说明：
            #   "auto"     — 模型自己决定要不要用工具（默认值）
            #   "required" — 强制模型必须调用至少一个工具
            #   "none"     — 禁止模型调用任何工具
            #   {"type": "function", "function": {"name": "xxx"}} — 强制调用指定工具
        )

        assistant_message = response.choices[0].message # ②模型的消息回复
                        #response 这个对象里有个叫 choices 的属性，它是一个列表。
                         # 因为 API 支持一次请求让模型返回多个候选回复，所以它用列表来装——就算只有 1 个回复，也放在列表里。
                         # choices[0] 就是"取第 1 个回复"
                         # .message 回复里的消息 对象 有.content .tool_calls .role属性
        # --- 情况 A：模型要调用工具（可能是多个！）---
        if assistant_message.tool_calls:
            messages.append(assistant_message)  # 把模型的"我想调工具"这个决策加入对话历史

            print(f"\n🧠 第 {turn + 1} 轮思考：模型决定调用 {len(assistant_message.tool_calls)} 个工具")

            # 遍历所有工具调用（可能 1 个，也可能 2-3 个）
            for i, tool_call in enumerate(assistant_message.tool_calls):
            #for...in... 遍历 
            #enumerate(可以遍历的集合)  遍历集合，同时获取索引和元素
                tool_name = tool_call.function.name # 从模型回复里挖出工具名："get_weather"
                arguments = json.loads(tool_call.function.arguments) # 从模型回复里挖出参数，字符串→字典：{"city":"杭州"}

                print(f"\n   🔧 工具 {i+1}：{tool_name}")
                print(f"      参数：{arguments}")

                result = execute_tool(tool_name, arguments)
                print(f"      结果：{result}")

                # 每个工具的结果都要单独追加，用 tool_call_id 对应
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,  # ← 这个 ID 让模型知道"这是哪个工具调用的结果"
                    "content": result
                })

            continue  # 回到循环开头，让模型根据所有工具结果继续思考

        # --- 情况 B：模型直接回复 ---
        reply = assistant_message.content
        print(f"\n🤖 助手：{reply}")
        return reply

    print("⚠️ 达到最大循环次数")


# ============================================================
# 第 4 步：测试各种场景
# ============================================================
if __name__ == "__main__":   # 判断"这个文件是被直接运行的，还是被别人 import 的"
                             # 如果是直接运行，就执行下面的代码
                             # 如果是被别人 import，就不执行下面的测试代码  例如 from 03_multi_tool_agent import run_agent  （import会先运行整个文件在获取run_agent函数）
    # 场景 1：只需要 1 个工具
    print("=" * 60)
    print("场景 1：单工具调用 — 模型选择 get_weather")
    print("=" * 60)
    run_agent("杭州今天天气怎么样？")

    # 场景 2：只需要另 1 个工具
    print("\n\n" + "=" * 60)
    print("场景 2：单工具调用 — 模型选择 calculate")
    print("=" * 60)
    run_agent("帮我算一下 127 乘以 36 等于多少？")

    # 场景 3：需要知识库搜索
    print("\n\n" + "=" * 60)
    print("场景 3：单工具调用 — 模型选择 search_knowledge")
    print("=" * 60)
    run_agent("公司的年假制度是怎样的？")

    # 场景 4：一次需要多个工具（重点！）
    print("\n\n" + "=" * 60)
    print("场景 4：多工具并行调用 — 模型同时调用多个工具")
    print("=" * 60)
    run_agent("杭州今天天气怎么样？另外帮我算一下 (1500 + 800) * 0.85 等于多少？")

    # 场景 5：不需要任何工具
    print("\n\n" + "=" * 60)
    print("场景 5：无需工具 — 模型直接回答")
    print("=" * 60)
    run_agent("你好，介绍一下你自己。")


# ============================================================
# 学完这个脚本后你应该理解的核心概念
# ============================================================
"""
1. 多工具选择：模型靠 description 判断该用哪个工具
   → 所以 description 要写得精确！不然模型会选错工具

2. 并行调用：模型可以一次返回多个 tool_calls
   → 你需要遍历全部执行，每个结果都要用 tool_call_id 对应回去

3. tool_choice 参数：控制模型的工具使用策略
   → "auto"（默认，模型自行判断）
   → "required"（强制用工具）
   → "none"（禁止用工具）

4. 工具数量的权衡：
   → 工具太少：Agent 能力有限
   → 工具太多：模型容易选错，且 token 消耗大（每个工具定义都占 token）
   → 实际项目通常 5-15 个工具比较合理

下一步学习方向：
→ 03 学会了多工具，接下来学 RAG（04_rag_basics.py）
→ RAG 本质上就是一个特殊的"工具"：搜索向量数据库，返回相关文档片段
→ 你会发现 RAG = search_knowledge 工具的"高级版"
"""
