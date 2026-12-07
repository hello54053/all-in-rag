import os
# 如在国内网络环境下无法直接访问 Hugging Face，可取消下面这行注释启用镜像站
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 从项目或当前目录的 .env 文件中加载环境变量（如 API Key）
load_dotenv()

# 配置全局大语言模型（使用 AiHubMix 提供的兼容 OpenAI 接口的模型）
Settings.llm = OpenAILike(
    model="glm-4.7-flash-free",              # 指定调用的模型名称
    api_key=os.getenv("AIHUBMIX_API_KEY"),   # 从环境变量读取 AiHubMix 的 API Key
    api_base="https://aihubmix.com/v1",      # 指定接口基础地址
    is_chat_model=True                       # 声明为对话模型（Chat Completions 接口）
)

# 备用配置：如需改用 DeepSeek 官方接口，可取消下方注释并注释掉上面的 Settings.llm
# Settings.llm = OpenAI(
#     model="deepseek-chat",
#     api_key=os.getenv("DEEPSEEK_API_KEY"),
#     api_base="https://api.deepseek.com"
# )

# 配置全局文本嵌入模型（用于将文档块和查询语句转换为向量）
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 读取指定路径的本地 Markdown 文件，并转换为 LlamaIndex 的 Document 对象列表
docs = SimpleDirectoryReader(
    input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]
).load_data()

# 基于文档构建内存向量索引（内部会自动完成文本分块、向量化与存储）
index = VectorStoreIndex.from_documents(docs)

# 将向量索引转换为查询引擎，用于接收自然语言问题并生成答案
query_engine = index.as_query_engine()

# 打印查询引擎当前使用的默认提示词模板，便于调试与查看
print(query_engine.get_prompts())

# 向查询引擎提问：执行“检索相关文档 -> 拼接提示词 -> 调用大模型生成”并返回结果
print(query_engine.query("文中举了哪些例子?"))