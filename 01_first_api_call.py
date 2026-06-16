"""
你的第一个 LLM API 调用
========================
这个脚本演示了最基本的"用代码调用大模型"流程。
对比你之前在网页上跟 ChatGPT 聊天，这次是你用 Python 代码发送请求。

核心流程：
  Python 代码 → 构造请求 → 发送给 DeepSeek 服务器 → 服务器返回结果 → 你的代码拿到回复
"""

import os
from openai import OpenAI

# ============================================================
# 第 1 步：创建客户端，连接到 DeepSeek
# ============================================================
# DeepSeek 的 API 兼容 OpenAI 格式，所以用 OpenAI 的 SDK 就行
# base_url 告诉 SDK 要去哪里发送请求（默认是 api.openai.com，我们改成 DeepSeek 的地址）
# api_key 是你的身份凭证，就像你登录网站的密码

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # 从环境变量读取 Key，不要硬编码在代码里！
    base_url="https://api.deepseek.com",     # DeepSeek 的 API 地址
)

# ============================================================
# 第 2 步：构造消息，发送请求
# ============================================================
# messages 是一个列表，每个元素是一个字典，代表对话中的一条消息
# 角色（role）有三种：
#   "system"  → 系统指令，告诉模型"你是谁""怎么做"
#   "user"    → 用户说的话（你输入的）
#   "assistant" → 模型回复的话

response = client.chat.completions.create(
    model="deepseek-chat",  # DeepSeek 的模型名称，相当于 ChatGPT 的 "gpt-4"
    messages=[
        {
            "role": "system",
            "content": "你是一个乐于助人的助手，回答简洁明了。"
        },
        {
            "role": "user",
            "content": "什么是 API？用一句话解释。"
        }
    ],
    temperature=0.7,  # 控制随机性：0=确定性强，1=更随机多样
    max_tokens=200,   # 限制回复最大长度（token ≈ 英文单词/中文单字）
)

# ============================================================
# 第 3 步：提取并打印回复
# ============================================================
# response 是一个对象，回复内容藏在 choices[0].message.content 里
# 这是 OpenAI SDK 的标准结构，几乎所有兼容 OpenAI 格式的 API 都是这样

reply = response.choices[0].message.content

print("=" * 60)
print("🤖 模型的回复：")
print("=" * 60)
print(reply)
print("=" * 60)

# 再看看 response 对象里还有什么有用信息
print(f"\n📊 额外信息：")
print(f"   模型：{response.model}")
print(f"   消耗 Token：{response.usage.total_tokens}（输入 {response.usage.prompt_tokens} + 输出 {response.usage.completion_tokens}）")
