"""
步骤8：FastAPI后端服务主入口

作用：提供基于RAG技术的中医师承智能助手API服务

核心功能：
  1. FastAPI Web应用启动和生命周期管理
  2. 兼容OpenAI格式的聊天API接口
  3. 支持流式和非流式响应
  4. 完整的日志记录和错误处理
  5. 数据库连接池和状态图初始化

"""

# =============================================== 导入依赖环境库 ===============================================
import os                                                                   # 操作系统接口，处理文件路径和环境变量
import re                                                                   # 正则表达式匹配和处理字符串
import json                                                                 # JSON数据的序列化和反序列化
import uvicorn                                                              # 用于运行FastAPI应用
import logging                                                              # 日志模块，记录程序运行时的信息
import sys                                                                  # 系统模块，用于处理系统相关的操作，如退出程序
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time                                                                 # 时间模块
import uuid                                                                 # 用于生成唯一标识符
from contextlib import asynccontextmanager                                  # 定义异步上下文管理器
from typing import List, Tuple                                              # 类型提示，定义列表和可选参数
from fastapi import FastAPI, HTTPException, Depends                         # 创建Web应用和处理HTTP异常
from fastapi.responses import JSONResponse, StreamingResponse               # 返回JSON和流式响应
from concurrent_log_handler import ConcurrentRotatingFileHandler            # 日志拦截器
from typing import Optional                                                 # 类型提示工具
from pydantic import BaseModel, Field                                       # 导入Pydantic的基类和字段定义工具  
from psycopg_pool import ConnectionPool                                     # 数据库连接池                        
from ragAgent import (                                                      # 从自定义的库中引入函数
    ToolsConfig,                                                             # 工具配置管理类
    create_graph,                                                           # 创建RAG状态图
    save_graph_visualization,                                               # 保存状态图可视化
    ConnectionPoolError,                                                    # 连接池异常类
    monitor_connection_pool,                                                # 连接池监控函数
)
from utils.llms import get_llm                                              # LLM模型配置模块
from utils.tools_config import get_tools                                    # 工具配置模块
from utils.config import Config                                             # 统一配置信息

# =============================================== LangSmith配置 ===============================================
# 设置LangSmith环境变量 进行应用跟踪，实时了解应用中的每一步发生了什么
# os.environ["LANGCHAIN_TRACING_V2"] = "true"
# os.environ["LANGCHAIN_API_KEY"] = ""


# =============================================== 日志系统配置 ===============================================
# 创建日志器实例，使用当前模块名
logger = logging.getLogger(__name__)

# 设置日志级别为DEBUG，记录详细信息，生产环境可使用INFO级别
logger.setLevel(logging.DEBUG)
# logger.setLevel(logging.INFO) 
 
# 清空默认处理器，避免重复日志
logger.handlers = []

# 创建并发轮转文件处理器，支持多线程环境
handler = ConcurrentRotatingFileHandler(
    Config.log_file_path,                            # 日志文件路径
    maxBytes=Config.log_file_max_bytes,              # 单个文件最大5MB
    backupCount=Config.log_file_backup_count,        # 保留3个备份文件
    encoding="utf-8"                                 # 解决乱码问题
)

#设置处理器级别为DEBUG
handler.setLevel(logging.DEBUG)

# 设置日志格式：时间-模块名-级别-消息
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

# 将处理器添加到日志器
logger.addHandler(handler)


# =============================================== API数据模型定义 ===============================================
# 兼容OpenAI API格式的数据结构

# 定义消息数据模型
class Message(BaseModel):
    role: str               # 消息角色：user/assistant/system
    content: str            # 消息内容


# 定义聊天请求模型
class ChatCompletionRequest(BaseModel):
    messages: List[Message]                     # 消息列表
    stream: Optional[bool] = False              # 是否流式响应，默认False
    userId: Optional[str] = None                # 用户ID
    conversationId: Optional[str] = None        # 会话ID


# 定义响应选择项模型
class ChatCompletionResponseChoice(BaseModel):
    index: int                                  # 选择项索引
    message: Message                            # 响应消息
    finish_reason: Optional[str] = None         # 结束原因


# 定义完整响应模型
class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")         # 唯一响应ID
    object: str = "chat.completion"                                                 # 对象类型
    created: int = Field(default_factory=lambda: int(time.time()))                  # 创建时间戳
    choices: List[ChatCompletionResponseChoice]                                     # 响应选择项列表
    system_fingerprint: Optional[str] = None                                        # 系统指纹


# =============================================== 功能函数定义 ===============================================
def format_response(response):
    """
    格式化响应文本，提升可读性
    参数:
        response: 待格式化的原始文本
    返回值:
        str: 格式化后的文本，包含清晰的段落分隔和代码块标记
    """
    # 使用正则表达式按连续换行符分割段落
    paragraphs = re.split(r'\n{2,}', response)
    # 存储格式化后的段落
    formatted_paragraphs = []  

    # 遍历每个段落进行处理
    for para in paragraphs:
        # 处理包含代码块的段落
        if '```' in para:
            # 按代码块标记分割
            parts = para.split('```')
            for i, part in enumerate(parts):
                # 奇数索引为代码块内容
                if i % 2 == 1:
                    parts[i] = f"\n```\n{part.strip()}\n```\n"
            # 重新组合段落
            para = ''.join(parts)  
        # 处理普通文本段落
        else:
            # 句号后添加换行  
            para = para.replace('. ', '.\n')  

        # 移除首尾空白字符后添加到结果列表
        formatted_paragraphs.append(para.strip())

    # 用双换行符连接所有段落
    return '\n\n'.join(formatted_paragraphs)


# FastAPI应用生命周期管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    管理FastAPI应用的生命周期：启动初始化和关闭清理
    参数:
        app: FastAPI应用实例
    返回值:
        None: 初始化完成后yield，应用运行期间保持，退出时执行清理
    主动抛出异常:
        ConnectionPoolError: 数据库连接池相关异常
        Exception: 其他未预期异常
    """
    global graph, tool_config  # 声明全局变量
    db_connection_pool = None  # 初始化连接池变量


    # ========== 应用启动初始化阶段 ==========
    try:
        # 初始化LLM模型,获取聊天和嵌入模型
        llm_chat, llm_embedding = get_llm(Config.llm_type)  

        # 获取并配置工具
        tools = get_tools(llm_embedding)    # 基于嵌入模型获取工具列表
        tool_config = ToolsConfig(tools)     # 创建工具配置实例

        # 创建数据库连接池
        connection_kwargs = {
            "autocommit": True,         # 自动提交事务
            "prepare_threshold": 0,     # 无预准备阈值
            "connect_timeout": 5        # 连接超时5秒
        }

        db_connection_pool = ConnectionPool(
            conninfo=Config.db_uri,         # 数据库连接字符串
            max_size=20,                    # 最大连接数
            min_size=2,                     # 最小活跃连接数
            kwargs=connection_kwargs,       # 连接参数
            timeout=10                      # 获取连接超时10秒
        )

        # 打开连接池并进行验证
        try:
            db_connection_pool.open()                                   # 打开连接池
            logger.info("Database connection pool initialized")         # 记录成功日志
            logger.debug("Database connection pool initialized")        # 详细调试信息
        except Exception as e:
            logger.error(f"Failed to open connection pool: {e}")        # 记录失败日志
            raise ConnectionPoolError(f"无法打开数据库连接池: {str(e)}")

        # 启动连接池监控
        monitor_thread = monitor_connection_pool(db_connection_pool, interval=60)

        # 创建RAG状态图
        try:
            graph = create_graph(db_connection_pool, llm_chat, llm_embedding, tool_config)
        except ConnectionPoolError as e:
            logger.error(f"Graph creation failed: {e}")
            # 状态图创建失败则退出程序
            sys.exit(1)  

        # 保存状态图可视化
        save_graph_visualization(graph)

    except ConnectionPoolError as e:
        logger.error(f"Connection pool error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)

    # 应用运行期间，等待请求处理
    yield  


    # ========== 应用关闭清理阶段 ==========
    if db_connection_pool and not db_connection_pool.closed:
        db_connection_pool.close()                      # 关闭连接池
        logger.info("Database connection pool closed")  # 记录关闭日志

    logger.info("The service has been shut down")  # 记录服务关闭日志


# =============================================== FastAPI应用实例 ===============================================
# 创建应用实例，绑定生命周期管理器
app = FastAPI(lifespan=lifespan)  


# =============================================== 响应处理函数 ===============================================
async def handle_non_stream_response(user_input, graph, tool_config, config):
    """
    处理非流式响应，等待完整结果后返回
    参数:
        user_input: 用户输入内容
        graph: RAG状态图实例
        tool_config: 工具配置对象
        config: 运行时配置（包含用户ID、会话ID等）
    返回值:
        JSONResponse: 格式化的JSON响应对象
    """
    content = None  # 初始化响应内容

    try:
        # 启动RAG状态图处理用户输入
        events = graph.stream(
            {"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0},
            config
        )

        # 遍历事件流，提取最终响应
        for event in events:
            for value in event.values():
                # 验证消息结构有效性
                if "messages" not in value or not isinstance(value["messages"], list):
                    logger.warning("No valid messages in response")
                    continue

                # 获取最新消息
                last_message = value["messages"][-1]  

                # 处理工具调用消息
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        if isinstance(tool_call, dict) and "name" in tool_call:
                            logger.info(f"Calling tool: {tool_call['name']}")
                    # 跳过工具调用消息，继续等待结果
                    continue  

                # 处理包含内容的消息
                if hasattr(last_message, "content"):
                    content = last_message.content

                    # 区分工具输出和模型输出
                    if hasattr(last_message, "name") and last_message.name in tool_config.get_tool_names():
                        tool_name = last_message.name
                        logger.info(f"Tool Output [{tool_name}]: {content}")
                    else:
                        logger.info(f"Final Response is: {content}")
                else:
                    logger.info("Message has no content, skipping")

    except ValueError as ve:
        logger.error(f"Value error in response processing: {ve}")
    except Exception as e:
        logger.error(f"Error processing response: {e}")

    # 格式化响应内容
    formatted_response = str(format_response(content)) if content else "No response generated"
    logger.info(f"Results for Formatting: {formatted_response}")

    # 构建API响应对象
    try:
        response = ChatCompletionResponse(
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content=formatted_response),
                    finish_reason="stop"
                )
            ]
        )
    except Exception as resp_error:
        logger.error(f"Error creating response object: {resp_error}")
        # 构造错误响应
        response = ChatCompletionResponse(
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content="Error generating response"),
                    finish_reason="error"
                )
            ]
        )

    # 记录并返回响应
    logger.info(f"Send response content: \n{response}")
    return JSONResponse(content=response.model_dump())


# 流式响应处理函数
async def handle_stream_response(user_input, graph, config):
    """
    处理流式响应，实时返回生成过程
    参数:
        user_input: 用户输入内容
        graph: RAG状态图实例
        config: 运行时配置
    返回值:
        StreamingResponse: 流式响应对象
    """
    async def generate_stream():
        """
        内部异步生成器，产生SSE格式的流式数据
        Yields:
            str: SSE格式的数据块
        """
        try:
            # 生成唯一的流ID
            chunk_id = f"chatcmpl-{uuid.uuid4().hex}"

            # 启动流式消息处理
            stream_data = graph.stream(
                {"messages": [{"role": "user", "content": user_input}], "rewrite_count": 0},
                config,
                stream_mode="messages"  # 消息流模式
            )

            # 处理每个流式数据块
            for message_chunk, metadata in stream_data:
                try:
                    node_name = metadata.get("langgraph_node") if metadata else None
                    # 仅处理特定节点的输出
                    if node_name in ["generate", "agent"]:
                        chunk = getattr(message_chunk, 'content', '')  # 获取消息内容
                        logger.info(f"Streaming chunk from {node_name}: {chunk}")

                        # 生成SSE格式数据块
                        chunk_data = {
                            'id': chunk_id,
                            'object': 'chat.completion.chunk',
                            'created': int(time.time()),
                            'choices': [{
                                'index': 0,
                                'delta': {'content': chunk},
                                'finish_reason': None
                            }]
                        }
                        yield f"data: {json.dumps(chunk_data)}\n\n"
                except Exception as chunk_error:
                    logger.error(f"Error processing stream chunk: {chunk_error}")
                    continue
          # 发送流结束标记
            end_chunk_data = {
                'id': chunk_id,
                'object': 'chat.completion.chunk',
                'created': int(time.time()),
                'choices': [{
                    'index': 0,
                    'delta': {},
                    'finish_reason': 'stop'
                }]
            }
            yield f"data: {json.dumps(end_chunk_data)}\n\n"
        except Exception as stream_error:
            logger.error(f"Stream generation error: {stream_error}")
            yield f"data: {json.dumps({'error': 'Stream processing failed'})}\n\n"
    # 返回流式响应对象
    return StreamingResponse(generate_stream(), media_type="text/event-stream")

# =============================================== API路由和依赖注入 ===============================================

# 依赖注入函数
async def get_dependencies() -> Tuple[any, any]:
    """
    获取全局依赖：graph和tool_config
    Returns:
        Tuple: (graph, tool_config) 元组
    Raises:
        HTTPException: 服务未初始化时抛出500错误
    """
    if not graph or not tool_config:
        raise HTTPException(status_code=500, detail="Service not initialized")
    return graph, tool_config


# 主要API路由 - 聊天完成接口
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, dependencies: Tuple[any, any] = Depends(get_dependencies)):
    """
    兼容OpenAI格式的聊天API接口
    Args:
        request: 聊天请求对象
        dependencies: 注入的依赖(graph, tool_config)
    Returns:
        JSONResponse或StreamingResponse: API响应结果
    Raises:
        HTTPException: 请求处理异常
    """
    try:
        graph, tool_config = dependencies

        # 验证请求有效性
        if not request.messages or not request.messages[-1].content:
            logger.error("Invalid request: Empty or invalid messages")
            raise HTTPException(status_code=400, detail="Messages cannot be empty or invalid")

        user_input = request.messages[-1].content
        logger.info(f"The user's user_input is: {user_input}")

        # 构建运行时配置
        config = {
            "configurable": {
                # 格式：userId@@conversationId，用于会话隔离
                "thread_id": f"{getattr(request, 'userId', 'unknown')}@@{getattr(request, 'conversationId', 'default')}",
                "user_id": getattr(request, 'userId', 'unknown')
            }
        }

        # 根据请求类型选择响应方式
        if request.stream:
            return await handle_stream_response(user_input, graph, config)  # 流式响应
        else:
            return await handle_non_stream_response(user_input, graph, tool_config, config)  # 非流式响应

    except Exception as e:
        logger.error(f"Error handling chat completion:\n\n {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================== 应用启动入口 ===============================================

if __name__ == "__main__":
    logger.info(f"Start the server on port {Config.port}")
    # 使用uvicorn启动FastAPI应用
    uvicorn.run(app, host=Config.host, port=Config.port)
