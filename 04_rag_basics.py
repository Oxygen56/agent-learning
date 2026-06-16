"""
第四个脚本：RAG 基础 — 让模型查文档再回答
================================================
之前的脚本里，模型只能基于自己的"知识"回答。
但模型不知道：
  - 你公司的内部文档
  - 最新的新闻
  - 你的笔记和资料

RAG (Retrieval-Augmented Generation, 检索增强生成) 就是解决这个：

  用户提问
    → 把问题变成向量
    → 在文档库里找最相似的几段
    → 把这几段 + 问题一起发给模型
    → 模型基于这些段落回答

核心理解：RAG = "先查资料，再回答" 的工作流。
模型不是"记住"了你的文档，而是"现查现答"。
"""

# ============================================================
# 准备工作（首次运行需要）
# ============================================================
# 在终端里安装依赖：
#     pip3 install sentence-transformers numpy
#
# sentence-transformers：把文字转成向量的工具
# 首次运行会下载一个模型（约 100MB），等几分钟
# ============================================================

import os
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ============================================================
# 第 1 步：准备"知识库"（你的文档）
# ============================================================
# 真实场景里这些文档来自：PDF、网页、数据库、Markdown 笔记...
# 学习阶段我们直接用 Python 列表存几段文字
# 关键点：每一段叫一个"chunk"（切片），通常 200-500 字一段

DOCUMENTS = [
    "公司年假制度：员工入职满 1 年享受 5 天年假，满 3 年享 10 天，满 5 年享 12 天，满 10 年享 15 天。年假当年有效，不可累计到下一年。",

    "请假流程：所有请假需提前 3 个工作日通过 OA 系统提交申请，紧急情况可先电话告知主管，事后 24 小时内补提交。病假需提供医院证明。",

    "差旅报销规定：差旅费需在出差结束后 5 个工作日内提交报销，需附发票原件。市内交通费每月不超过 500 元，超出部分需主管审批。",

    "API 接口限流：免费用户每分钟最多调用 60 次接口，付费用户每分钟 600 次。超过限流会返回 429 状态码，建议客户端实现指数退避重试。",

    "数据安全规范：所有用户数据必须加密存储，禁止在日志中打印用户密码、手机号、身份证等敏感信息。开发环境不得使用真实生产数据。",

    "代码审查流程：所有合并到主分支的代码必须经过至少 1 位高级工程师审查通过。审查重点：可读性、性能、安全漏洞、单元测试覆盖率。",

    "员工福利：公司提供五险一金、补充医疗保险、年度体检、节日福利、生日礼物、健身房补贴（每月 200 元）和图书购买补贴（每年 1000 元）。",
]

# ============================================================
# 第 2 步：加载 Embedding 模型（把文字转成向量）
# ============================================================
# Embedding 模型的作用：把一段文字转成一个数字向量（如 384 维）
# 语义相似的文字 → 向量也相似（数学上"距离近"）
#
# 这里用一个支持中文的小模型：paraphrase-multilingual-MiniLM-L12-v2
# 首次运行会下载，之后从缓存读取（~/.cache/huggingface）

print("⏳ 加载 Embedding 模型（首次运行需要下载）...")
embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2") 
#SentenceTransformer(...) 加载一个"句子向量化"模型
# "paraphrase-multilingual-MiniLM-L12-v2" 模型的名字
# embedder  存到变量embedder中，后面用它把文字变数字
print("✅ 模型加载完成\n")

# ============================================================
# 第 3 步：把所有文档变成向量（建立"向量索引"）
# ============================================================
# 真实项目里这些向量会存进向量数据库（FAISS / Chroma / Milvus）
# 学习阶段我们直接存进 numpy 数组

print("⏳ 将文档转换为向量...")
DOC_VECTORS = embedder.encode(DOCUMENTS)
# OCUMENTS 是一个列表，里面有好几条文本。
# encode() 一次性把它们全部转成向量
# 用户每次提问时，把问题也转成向量，然后和 DOC_VECTORS 里每一条比相似度，找出最相关的文档。
# DOC_VECTORS 是事先算好、存着备查的——不需要每次提问都重新编码知识库。
# DOC_VECTORS 形状：(7, 384) — 7 篇文档，每篇 384 维向量
print(f"✅ 完成！文档向量矩阵形状：{DOC_VECTORS.shape}\n")

# ============================================================
# 第 4 步：检索函数（RAG 的 R = Retrieval）
# ============================================================
# 给定一个问题，找出最相关的 top_k 篇文档
#
# 相似度计算：余弦相似度（cosine similarity）
# 简单理解：两个向量"方向越接近"，相似度越高（值越接近 1）

def retrieve(query: str, top_k: int = 2) -> list[str]:
    # retrieve 函数名，叫"检索"
    # query: str      第 1 个参数，类型是字符串——用户的查询
    # top_k: int = 2  第 2 个参数，类型是整数，——返回的文档数量，默认值为 2 
    # -> list[str]    返回值是一个字符串列表
    """
    输入：用户问题
    输出：最相关的 top_k 篇文档
    """
    # 把问题也转成向量
    query_vector = embedder.encode([query])  # 形状 (1, 384)

    # 计算问题向量与每篇文档向量的相似度
    # 余弦相似度 = (a · b) / (|a| * |b|)
    similarities = np.dot(DOC_VECTORS, query_vector[0]) / (
        np.linalg.norm(DOC_VECTORS, axis=1) * np.linalg.norm(query_vector[0])
    )

    # 取相似度最高的 top_k 个
    top_indices = np.argsort(similarities)[::-1][:top_k]
    #                   ↑ 排序索引            ↑ 倒序  ↑ 取前 k 个
    # np.argsort(similarities) 按值从小到大排序，返回索引而不是值。
    # [::-1] 倒序
    # [:top_k] 取前 k 个

    print(f"🔍 检索到 {top_k} 篇相关文档：")
    results = []
    for idx in top_indices:
        score = similarities[idx]
        doc = DOCUMENTS[idx]
        print(f"   [相似度 {score:.3f}] {doc[:40]}...")
        results.append(doc)
    print()

    return results


# ============================================================
# 第 5 步：生成函数（RAG 的 G = Generation）
# ============================================================
# 把检索到的文档拼进 prompt，让模型基于这些文档回答

def generate_answer(query: str, retrieved_docs: list[str]) -> str:
# ↑      ↑             ↑                ↑                      ↑
#定义  函数名    第1个参数（字符串）   第2个参数（列表）      返回值类型是字符串
#        ↑             ↑                ↑                      ↑
#     生成回答      用户的原始问题  刚才检索到的相关文档列表  给用户的最终回答
    """
    输入：用户问题 + 检索到的文档
    输出：模型基于文档生成的回答
    """
    # 把检索到的文档拼成"上下文"
    context = "\n\n".join([f"【文档{i+1}】{doc}" for i, doc in enumerate(retrieved_docs)])

    # 构造 prompt：核心是告诉模型"基于以下文档回答"
    system_prompt = (
        "你是一个公司知识库助手。请严格基于下面提供的【参考文档】回答用户问题。\n"
        "如果文档中没有相关信息，请直接说'文档中未提及'，不要编造答案。\n\n"
        f"【参考文档】\n{context}"  # ← RAG 的关键！把检索到的文档拼进 system
    )

    response = client.chat.completions.create( # ①调用SDK的方法  这里是一次网络请求，不是本地计算   response是模型回复的包裹
        model="deepseek-chat",   # 发给哪个大模型
        messages=[               # 发给模型的"对话消息列表"
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )

    return response.choices[0].message.content# ②模型的消息回复
        #response 这个对象里有个叫 choices 的属性，它是一个列表。
        # 因为 API 支持一次请求让模型返回多个候选回复，所以它用列表来装——就算只有 1 个回复，也放在列表里。
        # choices[0] 就是"取第 1 个回复"
        # .message 回复里的消息 对象 有.content .tool_calls .role属性


# ============================================================
# 第 6 步：完整的 RAG 流程
# ============================================================

def rag(query: str):
    """RAG 完整流程：检索 + 生成"""
    print(f"\n👤 用户：{query}")
    print("-" * 60)

    # Step 1: 检索（Retrieval）
    relevant_docs = retrieve(query, top_k=2)

    # Step 2: 生成（Generation）
    answer = generate_answer(query, relevant_docs)

    print(f"🤖 助手：{answer}\n")
    return answer


# ============================================================
# 第 7 步：测试不同场景
# ============================================================
if __name__ == "__main__":

    # 场景 1：能从文档中找到答案
    print("=" * 60)
    print("场景 1：标准检索 — 直接命中文档")
    print("=" * 60)
    rag("入职 4 年能休几天年假？")

    # 场景 2：换种说法，但语义相同（这就是向量检索的优势！）
    print("=" * 60)
    print("场景 2：换种说法 — 语义匹配的能力")
    print("=" * 60)
    rag("我请假应该走什么流程？")
    # 注意：用户没说"请假流程"，但向量能匹配上"请假"相关文档

    # 场景 3：跨多个文档的问题
    print("=" * 60)
    print("场景 3：组合信息 — 跨文档")
    print("=" * 60)
    rag("公司有哪些员工福利？")

    # 场景 4：文档里没有的问题（重点：模型不该编造！）
    print("=" * 60)
    print("场景 4：未知问题 — 模型应该说不知道")
    print("=" * 60)
    rag("公司股票代码是多少？")


# ============================================================
# 学完这个脚本后你应该理解的核心概念
# ============================================================
"""
1. RAG 的两个字母：
   - R (Retrieval) 检索：把问题变向量，在向量库找最相似的文档
   - G (Generation) 生成：把找到的文档拼进 prompt，让模型基于它回答

2. Embedding 是什么：
   - 把一段文字变成一个数字向量（如 384 维）
   - 语义相似的文字 → 向量"距离近"
   - 这是 RAG 能跨语言、跨表述方式匹配的关键

3. 余弦相似度：
   - 衡量两个向量"方向是否一致"
   - 值在 [-1, 1] 之间，越接近 1 越相似

4. RAG vs Tool Calling 的区别：
   - Tool Calling：模型主动决定"我要不要调工具"
   - RAG：你的代码主动"先查文档，再喂给模型"
   - 但你也可以把 RAG 包装成一个工具，让 Agent 自己决定要不要查

5. 真实项目的升级路径：
   - 文档存储：DOCUMENTS 列表 → 向量数据库（FAISS / Chroma / Milvus）
   - 文档来源：硬编码 → PDF / 网页 / 数据库自动加载
   - 切块策略：手动写 → 用 LangChain 的 TextSplitter 自动切
   - 检索方式：单一 Embedding → Hybrid Search（向量 + 关键词）

下一步学习方向：
→ 05 学 LangChain 框架，把今天手写的 RAG 改造成 LangChain 版本
→ 你会看到：DOCUMENTS → Loader, retrieve → Retriever, generate → Chain
→ 框架本质上就是把今天的代码"模块化"
"""
