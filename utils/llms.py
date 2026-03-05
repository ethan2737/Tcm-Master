"""
步骤2

集中配置LLM相关参数
支持：
    - OpenAI
    - Qwen
    - oneapi
    - ollama
"""

import os
import logging
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 加载 .env 文件
load_dotenv()

# 设置日志模板
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# 配置可用模型
models_config = {
    "openai":{
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "api_key": os.getenv("OPENAI_API_KEY"),
        "chat_model": "gpt-4o",
        "embedding_model": "text-embedding-3-small"
    },
    "qwen":{
        "base_url": os.getenv("DASHSCOPE_BASE_URL"),
        "api_key": os.getenv("DASHSCOPE_API_KEY"),
        "chat_model": "qwen-max",
        "embedding_model": "text-embedding-v1"
    },
    "oneapi":{
        "base_url": os.getenv("ONEAPI_BASE_URL", "http://139.224.72.218:3000/v1"),
        "api_key": os.getenv("ONEAPI_API_KEY"),
        "chat_model": "qwen-max",
        "embedding_model": "text-embedding-v"
    },
    "ollama":{
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": os.getenv("OLLAMA_API_KEY", "ollama"),
        "chat_model": "qwen2.5:32b",
        "embedding_model": "bge-m3:latest"
    }
}


# 配置默认模型和温度
default_llm_type = "qwen"
default_temperature = 0.0


# 自定义异常类：用于区分LLM初始化错误
class LLMInitializationError(Exception):
    """
    错误分类：指定错误类型，一目了然
    LLMInitializationError 继承 自 Exception 类，用于表示在初始化大型语言模型（LLM）时发生的错误。
    后续使用 raise 语法，会主动创建该异常实例并抛出。
    """
    pass


# 根据配置初始化 LLM 对象
def initialize_llm(llm_type: str=default_llm_type) -> tuple[ChatOpenAI, OpenAIEmbeddings]:
    """
    初始化 LLM 对象
    参数:
        llm_type (str): LLM 类型，可选值包括 "openai", "qwen", "oneapi", "ollama"
    返回:
        tuple: 包含 ChatOpenAI 和 OpenAIEmbeddings 实例的元组
    异常：
        LLMInitializationError: 当LLM初始化失败时抛出
    """
    try:
        # 检查 llm_type 是否有效
        if llm_type not in models_config:
            raise ValueError(f"不支持的LLM类型: {llm_type}，可用的类型有：{list(models_config.keys())}")
        config = models_config[llm_type]

        # 特殊处理ollama类型
        if llm_type == "ollama":
            os.environ["OLLAMA_API_KEY"] = "NA"
        
        # 创建LLM实例
        llm_chat = ChatOpenAI(
            api_key=config["api_key"],
            base_url=config["base_url"],
            model_name=config["chat_model"],
            temperature=default_temperature,
            # 配置超时时间为60秒，防止请求阻塞过久
            timeout=60,
            # 重试机制，最多重试3次
            max_retries=3
        )

        # 创建嵌入模型实例
        llm_embedding = OpenAIEmbeddings(
            api_key=config["api_key"],
            base_url=config["base_url"],
            model=config["embedding_model"],
            # Azure OpenAI 服务专属参数：用于指定 Azure OpenAI 部署的模型名称
            # 在 Azure 环境中，deployment 是实际部署的资源名，model 是模型类型
            # 兼容性考虑：虽然这里使用的是阿里云服务，但保留了 Azure 的参数结构，便于切换到 Azure
            deployment=config["embedding_model"],
            # 上下文长度检查开关：控制是否检查输入文本的长度
            # True（默认会检查）
            # 设置为 False：跳过长度检查，直接处理文本
            check_embedding_ctx_length=False
        )

        # 输出日志信息
        logger.info(f"成功初始化LLM类型: {llm_type}")
        return llm_chat, llm_embedding
    # 捕获并处理异常
    except ValueError as ve:
        logger.error(f"LLM初始化失败 - 无效的LLM类型: {str(ve)}")
        raise LLMInitializationError(f"LLM初始化失败 - 无效的LLM类型: {str(ve)}")
    except Exception as e:
        logger.error(f"LLM初始化失败: {str(e)}")
        raise LLMInitializationError(f"LLM初始化失败: {str(e)}")


def get_llm(llm_type: str=default_llm_type) -> ChatOpenAI:
    """
    获取初始化的 LLM 聊天模型对象，提供默认值和错误处理机制
    参数:
        llm_type (str): LLM 类型
    返回:
        ChatOpenAI: 初始化的聊天模型对象
    异常：
        LLMInitializationError: 当LLM初始化失败时抛出
    """
    try:
        # 尝试初始化指定类型的LLM
        return initialize_llm(llm_type)
    # 捕获初始化错误，尝试使用默认配置重试
    except LLMInitializationError as e:
        logger.warning(f"使用默认配置重试: {str(e)}")
        if llm_type != default_llm_type:
            # 仅当当前类型不是默认类型时，才尝试使用默认类型重试
            return initialize_llm(default_llm_type)
        # 如果已经是默认类型，直接抛出异常
        raise


if __name__ == "__main__":
    # 测试不同类型 LLM 初始化
    try:
        # 测试初始化 Qwen LLM
        llm_chat = get_llm("qwen")
        logger.info("LLM 测试初始化成功")

        # 测试无效类型
        # llm_chat = get_llm("invalid_type")

    except LLMInitializationError as e:
        logger.error(f"LLM 测试初始化失败: {str(e)}")