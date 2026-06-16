"""
第六个脚本：LangChain LCEL 入门 — 重写 01_first_api_call.py
===========================================================
目标：把 01 的"裸 SDK 调用"用 LangChain 的方式重写，看到区别。

01 手写版                        06 LangChain 版
───────────────────────────      ───────────────────────────
client = OpenAI(...)            → model = ChatOpenAI(...)
messages = [sys, user]          → ChatPromptTemplate + 占位符
client.chat...create(...)       → chain = prompt | model
choices[0].message.content      → response.content

LangChain 的三个核心概念（本脚本学习）：
  1. ChatOpenAI     — LangChain 包装后的模型客户端
  2. ChatPromptTemplate — 用占位符管理 Prompt
  3. LCEL（| 管道）  — 用竖线把组件串成链
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ============================================================
# 第 1 步：创建模型客户端（LangChain 版）
# ============================================================
# 对比 01：
#   client = OpenAI(api_key=..., base_url=...)
#   → model = ChatOpenAI(model=..., api_key=..., base_url=...)
#
# 区别：ChatOpenAI 返回的是 LangChain 的 AIMessage 对象，
# 不需要手动做类型转换，接入 LangGraph 零摩擦。

model = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    temperature=0.7,   #控制"创造力" 范围 0~2，值越低越保守，越高越敢乱说：
    max_tokens=200,    # 模型回复超过 200 token 就直接截断，防止废话太多或意外烧钱。
)

# ============================================================
# 第 2 步：用模板管理 Prompt（LangChain 的核心武器）
# ============================================================
# 对比 01：
#   messages = [
#       {"role": "system", "content": "你是一个乐于助人的助手..."},
#       {"role": "user", "content": "你好"}
#   ]
#
# LangChain 版：用 ChatPromptTemplate，{city} 是占位符
# 什么时候用：你的 system prompt 有变化的部分时，模板比手拼字符串干净

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手，回答简洁明了。"),
    ("user", "{user_input}")  # ← {user_input} 是占位符，调用时填入
])

# ============================================================
# 第 3 步：用 LCEL 管道串起来
# ============================================================
# 对比 01：你得写一串代码，调用 client.chat...，再手动提取回复
#
# LangChain 版：prompt | model 就是一条"处理流水线"
# | 读作"管道"——数据从左流到右
#
#   用户输入 → prompt（填入占位符） → model（调模型） → 回复
#
# 这就是 LCEL（LangChain Expression Language）

chain = prompt_template | model

# ============================================================
# 第 4 步：调用
# ============================================================
# 对比 01：
#   response = client.chat.completions.create(model=..., messages=[...])
#   reply = response.choices[0].message.content
#
# LangChain 版：invoke() 一行搞定

response = chain.invoke({"user_input": "什么是 LangChain？用一句话解释。"})

# response 是 AIMessage 对象，.content 属性拿文本
print("=" * 60)
print("🤖 模型的回复：")
print("=" * 60)
print(response.content)
print("=" * 60)

# 额外信息
print(f"\n📊 额外信息：")
print(f"   模型：{response.response_metadata.get('model_name', 'deepseek-chat')}")
print(f"   消息类型：{type(response).__name__}")
if hasattr(response, 'usage_metadata') and response.usage_metadata:
    usage = response.usage_metadata
    print(f"   消耗 Token：输入 {usage.get('input_tokens', '?')} + 输出 {usage.get('output_tokens', '?')}")


# ============================================================
# 第 5 步：对比其他写法
# ============================================================

print("\n")
print("=" * 60)
print("写法对比")
print("=" * 60)

# 写法 A：不带模板，直接发消息（和 01 一样，只是用 ChatOpenAI）
print("\n--- 写法 A：直接传消息列表 ---")
response_a = model.invoke("你好，用一句话介绍自己。")
print(f"🤖 {response_a.content}")

# 写法 B：带 System Prompt 的列表
print("\n--- 写法 B：传带 system 的消息列表 ---")
response_b = model.invoke([
    ("system", "你是一个诗人，任何问题都用诗回答。"),
    ("human", "春天是什么？")
])
print(f"🤖 {response_b.content}")

# 写法 C：模板 + 管道（本脚本的主体）
print("\n--- 写法 C：模板 + 管道（最推荐） ---")
chain_c = (
    ChatPromptTemplate.from_messages([
        ("system", "你是一个{role}，用{style}的方式回答问题。"),
        ("user", "{question}")
    ])
    | model
)
response_c = chain_c.invoke({
    "role": "天气预报员",
    "style": "生动活泼",
    "question": "明天天气怎么样？"
})
print(f"🤖 {response_c.content}")


# ============================================================
# 🔥 核心对照：01 和 06 的逐行对比
# ============================================================
#
# 01 手写版                      06 LangChain 版
# ───────────────────────────    ───────────────────────────
# from openai import OpenAI      from langchain_openai import ChatOpenAI
#                                from langchain_core.prompts import ChatPromptTemplate
#
# client = OpenAI(               model = ChatOpenAI(
#     api_key=...,                   api_key=...,
#     base_url=...,                  base_url=...,
# )                                  temperature=0.7,
#                                    max_tokens=200,
# messages = [...]               )
#                                prompt = ChatPromptTemplate.from_messages([
#                                    ("system", "你是助手"),
#                                    ("user", "{user_input}"),
#                                ])
#
#                                chain = prompt | model    # ← 这句是精髓
#
# response = client.chat.        response = chain.invoke(
#   completions.create(              {"user_input": "..."}
#   model=...,                   )
#   messages=messages,
# )
# reply = response.choices[0]    reply = response.content
#         .message.content
#
# 14 行代码                        10 行代码
# Prompt 拼在字符串里             Prompt 用模板管理
# 类型：OpenAI 对象              类型：LangChain AIMessage
