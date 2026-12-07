"""
重点对比三项指标：
- chunks 数量：chunk_size 越小，分块总数越多。
- 检索到的 3 个片段（Top-3）：看片段是否完整、是否包含“例子”相关段落、相邻片段是否有明显重叠。
- 最终回答：对比不同参数下，回答是否遗漏例子、是否出现断句或不相关内容。
"""
import os
import time  # 1. 新增导入 time 模块
# 如国内环境无法直连 Hugging Face，可取消下面注释
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()

markdown_path = "../../data/C1/markdown/easy-rl-chapter1.md"
question = "文中举了哪些例子？"

# 1. 只加载一次文档和嵌入模型，避免循环中重复读取和加载模型
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知：“抱歉，我无法根据提供的上下文找到相关信息来回答此问题。”

上下文:
{context}

问题: {question}

回答:""")

llm = ChatOpenAI(
    model="glm-4.7-flash-free",
    temperature=0.7,
    max_tokens=4096,
    api_key=os.getenv("AIHUBMIX_API_KEY"),
    base_url="https://aihubmix.com/v1",
)

# 直接输出纯文本字符串
chain = prompt | llm | StrOutputParser()

# 2. 定义要对比的参数组合：(chunk_size, chunk_overlap)
param_configs = [
    (300, 50),
    (1000, 200),
    (1800, 300),
]

for chunk_size, chunk_overlap in param_configs:
    print("=" * 80)
    print(f"实验参数: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
    print("=" * 80)

    # 按当前参数切分文档
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"总分块数 len(chunks): {len(chunks)}\n")

    # 构建临时内存向量库并检索 Top-3
    vectorstore = InMemoryVectorStore(embeddings)
    vectorstore.add_documents(chunks)
    retrieved_docs = vectorstore.similarity_search(question, k=3)

    # 打印检索出来的每个片段及长度
    for idx, doc in enumerate(retrieved_docs, start=1):
        preview = doc.page_content.replace("\n", " ")
        print(f"[检索片段 {idx} | 长度 {len(doc.page_content)} 字]: {preview[:180]}...")

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
    
    # 2. 用带重试的调用替换原来的单行 answer = chain.invoke(...)
    for attempt in range(3):
        try:
            answer = chain.invoke({"question": question, "context": docs_content})
            break
        except Exception as e:
            print(f"第 {attempt + 1} 次请求遇到限流/拥堵，5 秒后重试... ({e})")
            time.sleep(5)
    else:
        answer = "【多次重试后仍遇到上游算力不足，跳过本组生成】"

    print("\n【最终回答】")
    print(answer)
    print("\n")

    # 3. 可选：每组跑完后再稍微停顿 2 秒，降低连续请求触发限流的概率
    time.sleep(2)