"""
第二个脚本：Tool Calling — Agent 的核心机制
============================================
上一个脚本里，模型只能"说话"。
这个脚本让模型能"做事"——当它需要查天气时，它会通知你的代码去查，
你的代码查完把结果还给它，它再回答用户。

这个循环就是 Agent 的灵魂：

  用户提问 → 模型思考 → "我需要调工具！" → 你的代码执行工具
     → 结果还给模型 → 模型继续思考 → "还需要工具？" → ... → 最终回复
"""

import os  # 帮去环境变量里读 Key
import json  # 帮拆模型返回的 JSON 包裹
from openai import OpenAI # 引入 OpenAI 的 SDK（DeepSeek 兼容它）

client = OpenAI(   # 创建连接
    api_key=os.getenv("DEEPSEEK_API_KEY"),  #用你的 Key 证明身份
    base_url="https://api.deepseek.com",   #连接到 DeepSeek 服务器
)

# ============================================================
# 第 1 步：定义工具（Tool）
# ============================================================
# 告诉模型"你可以用这些工具"。模型不会真的执行工具——
# 它只是告诉你"我想调用 get_weather，参数是 city=杭州"
# 然后你的代码去真正执行。

TOOLS = [          # 最外层：列表。这里可以放多个工具  e.g. 查天气的工具,发邮件的工具,搜网页的工具……
    {                        #第 1 层：一个工具
        "type": "function",  #第 1 层：工具的类型是"函数"，你传参数给我，我执行完返回结果。这是目前最常用的类型。
        "function": {               #第 2 层：工具的说明书
            "name": "get_weather",  #第 2 层：工具名称，工具的唯一 ID，函数名
            "description": "查询指定城市的天气。只在用户问到某城市天气时调用。",  #第 2 层：工具描述。模型决定调不调工具，全靠这段描述
            "parameters": {              #第 3 层：需要什么参数
                "type": "object",        #第 3 层：参数的类型是对象（字典，在 Python 里就是字典），不是一个数字或字符串。包含多个字段 
                "properties": {               #第 4 层（最复杂的一层）：描述这个字典里有哪些字段。
                    "city": {                 # 字段名
                        "type": "string",     # 字段类型：字符串
                        "description": "城市名，例如 杭州、北京、上海"  # 字段描述
                    }
                },
                "required": ["city"]    #必须提供的参数  需要传一个叫 city 的字符串，内容是城市名
            }
        }
    }
]

# ============================================================
# 第 2 步：真正执行工具的函数
# ============================================================
# 当模型说"调 get_weather"时，这段代码去真正查天气
# 这里用模拟数据（学习阶段），实际项目中你会调用天气 API

def execute_tool(tool_name: str, arguments: dict) -> str:
# ↑      ↑           ↑                ↑               ↑
#定义  函数名    第1个参数（字符串）  第2个参数（字典）   返回值类型是字符串
#                    ↑                ↑
#             表示"要调哪个工具"   表示"调工具时传的参数"
    """执行工具调用，返回结果字符串"""  #三引号里的文字叫 docstring，函数的说明书，给人看的，不影响运行。
    if tool_name == "get_weather":  #判断是哪个工具
        city = arguments.get("city", "未知城市")  #从字典里取 "city" 键的值。如果模型没传 city（字典里没有这个键），就用默认值 "未知城市"，不会报错崩溃 
        # 学习阶段用模拟天气数据（真实场景换成 API 调用）
        weather_data = {
            "杭州": "多云转晴，温度 18-28°C，东北风 2-3 级",
            "北京": "晴，温度 22-35°C，南风 1-2 级",
            "上海": "小雨，温度 20-26°C，东风 3-4 级",
            "深圳": "雷阵雨，温度 25-32°C，西南风 2-3 级",
        }
        return weather_data.get(city, f"{city}：晴，温度 15-25°C") #先从字典里查这个城市的天气，如果查不到就返回默认值
                         # 如果字典里没有这个城市（比如用户问了"拉萨"），就用 f-string 拼一个默认回复："拉萨：晴，温度 15-25°C"
    else:
        return f"错误：未知工具 {tool_name}" #如果模型要求调一个没定义过的工具（比如只定义了 get_weather，但模型输出要调send_email），就返回错误信息。防御性编程——永远假设可能有意外。 

# ============================================================
# 第 3 步：Agent Loop — 核心！
# ============================================================
# 这就是 Agent 最核心的循环：
#   1. 把消息发给模型
#   2. 模型回复 —— 是直接回答，还是要求调工具？
#   3. 如果要调工具 → 执行工具 → 把结果加入消息 → 回到步骤 1
#   4. 如果直接回答 → 结束

def run_agent(user_question: str):  
# ↑      ↑            ↑               
#定义  函数名     参数（字符串）  
    """一个最简单的 Agent Loop"""
    messages = [  # 创建一个对话历史列表  messages不是一成不变的——它会在循环里越变越长，每条新消息都会追加进去。这就是模型的"记忆"。
        {"role": "system", "content": "你是一个乐于助人的助手。如果用户问天气，请调用 get_weather 工具查询。"},
        {"role": "user", "content": user_question}
    ]

    print(f"👤 用户：{user_question}\n")

    # 最多循环 5 次，防止无限循环
    for turn in range(5):  #range(5) 产生 0, 1, 2, 3, 4，等于说："最多循环 5 次"
        # --- 发送请求 ---
        response = client.chat.completions.create(  # ①调用SDK的方法  这里是一次网络请求，不是本地计算   response是模型回复的包裹
            model="deepseek-chat", # 发给哪个大模型
            messages=messages, # ←把整个对话历史发给模型
            tools=TOOLS,  # ←告诉模型可用的工具有哪些
        )

        assistant_message = response.choices[0].message  #②模型的消息回复
                         #response 这个对象里有个叫 choices 的属性，它是一个列表。
                         # 因为 API 支持一次请求让模型返回多个候选回复，所以它用列表来装——就算只有 1 个回复，也放在列表里。
                         # choices[0] 就是"取第 1 个回复"
                         # .message 回复里的消息 对象 有.content .tool_calls .role属性
        # --- 情况 A：模型要调用工具 ---
        if assistant_message.tool_calls:
            # 把模型的"我想调工具"这个决策加入对话历史
            messages.append(assistant_message)

            for tool_call in assistant_message.tool_calls:  #for x in y：   "把 y 里的东西，一个一个拿出来，每次取名叫做 x，然后对 x 做下面的事"
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)

                print(f"🔧 模型调用工具：{tool_name}")
                print(f"   参数：{arguments}")

                # 真正执行工具
                result = execute_tool(tool_name, arguments)
                 #                        ↑          ↑
                 #               "get_weather"  {"city":"杭州"}
                print(f"   结果：{result}\n")

                # 把工具的执行结果加入对话历史
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

            # 工具执行完了，回到循环开头，让模型根据结果继续思考
            continue

        # --- 情况 B：模型直接回复 ---
        reply = assistant_message.content
        print(f"🤖 助手：{reply}")
        return reply

    print("⚠️ 达到最大循环次数")

# ============================================================
# 运行
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("示例 1：需要调用工具的问题")
    print("=" * 60)
    run_agent("今天杭州天气怎么样？")

    print("\n")
    print("=" * 60)
    print("示例 2：不需要工具的问题")
    print("=" * 60)
    run_agent("你好，1+1等于几？")
