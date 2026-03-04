"""
步骤7：

RAG-Agent 智能体核心实现逻辑 - 基于Langgraph框架的，主要功能点：
1.定义workflow，分为5个核心节点
    - Agent （智能体）
    - call_tools （调用工具）
    - grade_documents (文档相关性评分)
    - rewrite （查询重写机制）
    - generate （模型生成）
2. 实现状态管理和消息流转逻辑
3. 提供工具配置和并行执行的能力
4. 管理用户记忆和会话状态
5. 处理数据库连接池和异常管理
6. 可视化前端交互页面

"""

# ============================================= 标准依赖库 =============================================
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))            # 添加项目根目录到Python路径

import logging
import threading                                                                        # 多线程管理与同步（并发执行工具调用）
import time
import uuid                                                                             # 生成唯一的会话Id和记忆存储键
from html import escape                                                                 # 存储用户记忆时转义特殊字符
from concurrent_log_handler import ConcurrentRotatingFileHandler                        # 并发日志处理器
from concurrent.futures import ThreadPoolExecutor, as_completed                         # 并发执行

# ============================================= 类型提示依赖库 =============================================
from typing_extensions import TypedDict                                                 # 类型化字典
# 类型注解工具：
# Literal 定义路由决策的固定选项
# Annotated 为状态字段添加元数据
# Sequence 定义消息序列的类型
# Optional 标记可选字段
from typing import Literal, Annotated, Sequence, Optional

# ============================================= langchain核心依赖库 =============================================
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate                   # 提示词模板
from langchain_core.messages import BaseMessage, ToolMessage                            # 消息基类，工具消息类
from langgraph.graph import StateGraph, START, END                                      # 状态图核心
from langgraph.graph.message import add_messages                                        # 消息追加函数
from langgraph.prebuilt import tools_condition, ToolNode                                # 工具条件和节点

# ============================================= 数据存储与配置依赖库 =============================================
from langgraph.store.base import BaseStore                                              # 基础存储接口
from langchain_core.runnables import RunnableConfig                                     # 运行配置
from langgraph.store.postgres import PostgresStore                                      # postgresql数据库

# 重试机制
# retry 装饰器，给函数添加重试机制 
# stop_after_attempt 停止策略，重试n次后停止
# wait_exponential 等待策略，每次重试等待的时间
# retry_if_not_exception_type 条件策略，遇到指定类型异常时不重试
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_not_exception_type

# ============================================= 数据模型与数据库导入依赖库 =============================================
from psycopg2 import OperationalError                                                   # 数据库操作异常
from psycopg_pool import ConnectionPool                                                 # 数据库连接池
from langgraph.checkpoint.postgres import PostgresSaver                                 # 数据库检查点保存，防止系统崩溃，用户数据隔离
from pydantic import BaseModel, Field                                                   # 数据模型，定义结构化数据类型，确保LLM输出符合规则

# ============================================= 自定义模块导入 =============================================
from utils.llms import get_llm                                                          # LLM模型配置模块
from utils.tools_config import get_tools                                                # 工具配置模块
from utils.config import Config                                                         # 统一配置信息


# ============================================= 系统日志配置 =============================================
# 创建日志记录器实例
logger = logging.getLogger(__name__)
# 设置日志级别为调试模式（DEBUG），如果是生产环境使用INFO级别
logger.setLevel(logging.DEBUG)
# 清空默认处理器，避免重复日志
logger.handlers = []
# 创建并发轮转文件处理器实例
handler = ConcurrentRotatingFileHandler(
    Config.log_file_path,                               # 日志保存路径
    maxBytes=Config.log_file_max_bytes,                 # 指定单个日志文件大小
    backupCount=Config.log_file_backup_count            # 指定保存文件数量
    )
# 设置并发轮转文件处理器级别和格式
handler.setLevel(logging.DEBUG)
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
# 将并发轮转文件处理器添加到日志记录器中
logger.addHandler(handler)

# ========================================== 定义RAG工作流中消息状态数据结构类 ==========================================
class MessagesState(TypedDict):
    # 对话历史存储，记录用户和AI的所有对话，add_messages在消息列表尾部追加，自动消息合并
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # 文档相关性评分，决策依据，决定下一步是生成答案，还是查询重写
    # yes -> generate
    # no -> rewrite
    relevance_score: Annotated[Optional[str], "Document relevance score: 'yes' or 'no'"]
    # 查询重写次数计数器, 防止无限重写循环，确保系统最终会给用户一个答案
    rewrite_count: Annotated[int, "Number of times query has been rewritten"]


# ============================================= 工具配置管理类 =============================================
class ToolsConfig:
    """负责工具的注册、路由配置、访问管理"""
    def __init__(self, tools):
        """
        初始化工具配置
        参数：tools 工具列表
        """
        self.tools = tools
        self.tool_names = {tool.name for tool in tools}                       # 提取工具名称集合
        self.tool_routing_config = self._build_routing_config(tools)        # 构建路由配置
        # 记录日志
        logger.info(f"Initialized ToolConfig with tools: {self.tool_names}, routing: {self.tool_routing_config}")
    

    # 工具路由
    def _build_routing_config(self, tools):
        """
        根据工具类型构建路由配置
        参数：tools 工具列表
        返回值：dict 工具名称到目标节点的映射配置字典
        """
        # 路由配置字典
        routing_config = {}
        # 遍历工具列表
        for tool in tools:
            # 将工具名称统一转小写，确保匹配一致性
            tool_name = tool.name.lower()
            # 根据工具的名称确定路由目标
            if "retrieve" in tool_name:
                # 如果是检索类工具，则需要路由至文档相关性评分节点
                routing_config[tool_name] = "grade_documents"
                logger.info(f"Tool: {tool_name} routed to 'grade_documents' (retrieval-tool)")
            # 非检索类工具
            else:
                # 路由到生成节点
                routing_config[tool_name] = "generate"
                logger.info(f"Tool: {tool_name} routed to 'generate' (non-retrieval-tool)")
            
            # 验证路由配置有效性
            if not routing_config:
                logger.warning("No tools provided or routing config is empty")
            return routing_config

    # 获取工具列表
    def get_tools(self):
        return self.tools
    
    # 获取工具名称集合
    def get_tool_names(self):
        return self.tool_names
    
    # 获取工具路由配置
    def get_tool_routing_config(self):
        return self.tool_routing_config
    

# ============================================= 文档相关性评分类 =============================================
class DocumentRelevanceScore(BaseModel):
    """
    文档相关性评分的结构化数据模型：使用二元评分结构
    相关 yes
    不相关 no
    """
    binary_score: str = Field(description="Relevance Score 'yes' or 'no'")


# ============================================= 数据库连接池异常类 =============================================
class ConnectionPoolError(Exception):
    """在抛出异常时，使用该类明确异常类型"""
    pass


# ============================================= 并行工具节点类 =============================================
class ParallelToolNode(ToolNode):

    """继承自ToolNode，支持多线程并发调用"""
    def __init__(self, tools, max_workers: int = 5):
        """
        初始化工具节点
        参数：tools 工具列表
             max_workers 最大线程数，默认是5
        """
        super().__init__(tools) # 调用父类初始化
        self.max_workers = max_workers # 设置最大并发线程数
    

    # 执行单个工具
    def run_single_tool(self, tool_call: dict, tool_map:dict) -> ToolMessage:
        """
        参数：
            tool_call:包含单次工具调用的完整参数信息，是一个字典，包含三个关键字段：
                name : 工具名称
                args : 工具参数（如查询条件、计算数值等）
                id : 工具调用的唯一标识符，在调用时生成

            tool_map:工具名称到工具实例的映射字典，结构如 [工具名称 : 工具实例] 

        返回结果：
            ToolMessage：工具执行结果的消息
        """
        try:
            # 提取工具名称
            tool_name = tool_call["name"]
            # 获取工具实例
            tool = tool_map.get(tool_name)
            # 验证工具
            if not tool:
                raise ValueError(f"Tool {tool_name} not found")
            
            # 执行工具 invoke是langchain的标准调用接口，args包含了工具执行所需要的输入参数
            result = tool.invoke(tool_call["args"])

            # 返回执行结果的消息
            return ToolMessage(
                content=str(result),
                # 当LLM决定调用工具时，langchain会为每个工具调用自动分配唯一ID
                # 通过返回相同ID，将执行结果与原始调用关联
                tool_call_id=tool_call["id"],
                name=tool_name
            )
        except Exception as e:
            # 记录错误日志，当工具获取失败时，tool_name 为 None；当Id获取失败时，使用“unknown”作为默认值
            # 这种方式为一种防御性变成，确保系统不会因为缺失信息而崩溃
            logger.error(f"Error executing tool {tool_call.get('name','unknown')}:{e}")
            # 返回错误消息
            return ToolMessage(
                content=f"Error:{str(e)}",
                tool_call_id=tool_call["id"],
                name=tool_call.get("name","unknown")
            )
    
    def __call__(self, state: dict) -> dict:
        """
        并行执行所有工具调用的主方法
        参数：
            state : 当前字典状态，包含对话历史消息和工具调用信息
        
        返回结果：
            dict : 更新后的状态，包含工具执行结果 
        """
        # 输出日志信息
        logging.info("ParallelToolNode processing tool calls")

        # 获取对话历史中的最后一条信息
        last_message = state["messages"][-1]
        # 从最后一条信息中获取调用工具的属性，如果不存在则使用默认值，空列表；getattr(对象，属性，默认值)
        tool_calls = getattr(last_message, "tool_calls", [])

        """
        这里tool_calls的结构
        tool_calls = [
                {
                    "name": "retrieve",
                    "args": {"query": "血压记录"},
                    "id": "call_abc123"
                },
                {
                    "name": "multiply",
                    "args": {"a": 5, "b": 3},
                    "id": "call_def456"
                }
            ]
        
        """

        # 检查是否有工具调用
        if not tool_calls:
            # 记录警告日志
            logger.warning("No tool calls found in state")
            return {"messages":[]}
        
        # 准备并行执行的环境，形成工具映射字典
        tool_map = {tool.name: tool for tool in self.tools}
        # 创建结果收集列表
        results = []

        # 创建线程池
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有工具调用任务到线程池
            future_to_tool = {
                # Future对象，代表未来的执行结果
                # executor.submit(函数名，参数1，参数2，...)
                executor.submit(self._run_single_tool, tool_call, tool_map): tool_call for tool_call in tool_calls
            }

            # 收集执行结果：as_completed()的作用是按执行顺序获取 Future 对象
            # 一旦有任务完成，就立刻处理，提高响应速度
            # future_to_tool 是 Future 对象的集合
            for future in as_completed(future_to_tool):
                try:
                    # 获取工具执行结果
                    result = future.result()
                    # 将单一工具执行结果，添加到结果列表中
                    results.append(result)
                except Exception as e:
                    # 记录错误日志
                    logger.error(f"Tool execution faild: {e}")
                    tool_call = future_to_tool[future]
                    results.append(ToolMessage(
                        content=f"Unexpected error: {str(e)}",
                        tool_call_id=tool_call["id"],
                        name=tool_call.get("name","unknown")
                    ))
        # 返回执行结果
        logger.info(f"Completed {len(results)} tool calls")
        return {"messages":results}
    
    """
    完整执行流程示例

        假设有以下工具调用：

        输入状态
        state = {
            "messages": [
                Message(content="帮我查询血压并计算5x3"),
                Message(
                    content="",
                    tool_calls=[
                        {"name": "retrieve", "args": {"query": "血压"}, "id": "call_1"},
                        {"name": "multiply", "args": {"a": 5, "b": 3}, "id": "call_2"}
                    ]
                )
            ]
        }

        执行过程：
        1. 提取 tool_calls = [{"name": "retrieve", ...}, {"name": "multiply", ...}]
        2. 构建 tool_map = {"retrieve": retriever_tool, "multiply": multiply_tool}
        3. 并行提交两个任务
        4. 等待并收集结果
        5. 返回 {"messages": [ToolMessage_1, ToolMessage_2]}
    
    """

# ============================================= 获取用户最新问题方法 =============================================
def get_latest_question(state: MessagesState) -> Optional[str]:
    """
    从状态中安全提取用户最新的问题
    参数：
        state : 对话状态，包含消息历史，消息按时间顺序存储，包含人类消息、AI消息、工具消息等类型
    返回值：
        Optional[str] : 用户的最新问题，如果获取失败则为 None
    """
    try:
        # 验证消息列表的有效性
        # isinstance() 检查对象的类型
        if not state.get("messages") or not isinstance(state["messages"], (list, tuple)) or len(state["messages"]) == 0:
            # 记录日志
            logger.warning("No valid messages found in state for getting latest question.")
            return None
        
        # 逆序查找最新的用户消息
        # reversed() 反向迭代，从最新消息开始查找
        for message in reversed(state['messages']):
            # 检查消息类型是 HumanMessage 还是 AIMessage
            # hasattr() 安全检查message 对象 是否具有 content 属性
            if message.__class__.__name__ == "HumanMessage" and hasattr(message, "content"):
                return message.content
        
        # 记录日志
        logger.info("No HumanMessage found in state")
        return None
    
    except Exception as e:
        logger.error(f"Error getting latest question:{e}")
        return None


# ============================================= 消息过滤方法 =============================================
def filter_messages(messages: list) -> list:
    """
    过滤消息列表，仅保留 HumanMessage 和 AIMessage 类型消息
    参数：
        messages ：消息列表
    返回值：
        过滤后的消息列表
    """
    filtered = [msg for msg in messages if msg.__class__.__name__ in ['HumanMessage','AIMessage']]
    # 如果过滤后的消息超过5条，返回最后5条，否则返回过滤后的完整列表
    return filtered[-5:] if len(filtered) > 5 else filtered


# ============================================= 存储用户信息，实现记忆的方法 =============================================
def store_memory(question: BaseMessage, config: RunnableConfig, store: BaseStore) -> str:
    """
    在postgresql数据库中存储用户输入过程中需要记忆的信息
    参数：
        question : 用户输入的消息
        config : 运行时配置
        store : 数据存储实例
    返回值：
        str : 与用户相关的记忆信息字符串
    """
    # 存储空间：memories 是存储记忆的数据类型，从运行时配置中获取用户Id，用于实现用户之间的数据隔离
    namespace = ("memories",config["configurable"]["user_id"])
    try:
        # 在命名空间中搜索关于用户问题的记忆
        memories = store.search(namespace, query=str(question.content))
        # 提取每个记忆项中的 "data" 字段，用换行符拼接成字符串，便于后续AI对话上下文
        user_info = "\n".join(d.value["data"] for d in memories)

        # 记忆触发条件：如果包含“记住”，则存储为新记忆
        if "记住" in question.content.lower():
            # 对要求记忆的内容做安全处理，转义HTML特殊字符
            memory = escape(question.content)
            # 将记忆持久化存储到数据库中，使用uuid作为记忆的Id，以{"data": memory}格式存储内容
            store.put(namespace, str(uuid.uuid4()), {"data": memory})
            # 记录日志
            logger.info(f"Stored Memory: {memory}")
        
        return user_info
    except Exception as e:
        logger.error(f"Error in store memory : {e}")
        return ""


# ============================================= LLM 处理链 =============================================
def create_chain(llm_chat, template_file: str, structured_output=None):
    """
    创建 LLM 的处理链，加载提示模板并绑定模型，使用缓存避免重复读取文件

    参数：
        llm_chat : 语言模型实例
        template_file : 提示模板文件路径
        structured_output : 可选的结构化输出模型
    
    返回值：Runable 配置好的处理链
    异常： FileNotFoundError 如果模板文件不存在
    """
    # 定义静态缓存和线程安全锁，仅在函数第一次调用时初始化
    if not hasattr(create_chain, "prompt_cache"):
        # 静态缓存字典
        create_chain.prompt_cache = {}
        # 线程锁，确保缓存的读写是线程安全的
        create_chain.lock = threading.Lock()
    
    try:
        # 先检查缓存，无锁访问
        if template_file in create_chain.prompt_cache:
            prompt_template = create_chain.prompt_cache[template_file]
            logger.info(f"Using cached prompt template for {template_file}")
        else:
            # 使用锁保护缓存访问
            with create_chain.lock:
                # 检查缓存中是否已有该模板
                if template_file not in create_chain.prompt_cache:
                    # 记录加载并缓存日志
                    logger.info(f"Loading and caching prompt template from {template_file}")
                    # 从文件中加载模板并存入缓存中
                    create_chain.prompt_cache[template_file] = PromptTemplate.from_file(template_file, encoding="utf-8")
                # 从缓存中获取提示模板
                prompt_template = create_chain.prompt_cache[template_file]
        
        # 使用模板内容，创建聊天提示模板
        prompt = ChatPromptTemplate.from_messages([("human", prompt_template.template)])
        # 返回提示模板与LLM的组合链，如果有结构化输出则绑定
        return prompt | (llm_chat.with_structured_output(structured_output) if structured_output else llm_chat)

    except FileNotFoundError:
        logger.error(f"Template file: {template_file} not found")
        raise

# ============================================= 数据库连接池测试函数 =============================================
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), retry=retry_if_not_exception_type(OperationalError))
def test_connection(db_connection_pool: ConnectionPool) -> bool:
    """
    测试数据库连接池是否可用
    重试机制：
        stop_after_attempt(3) 最多重试3次，
        wait_exponential(multiplier=1, min=2, max=10) 指数退避等待2-10秒，
        retry_if_not_exception_type(OperationalError) 仅对数据库操作错误重试
    """
    # 从连接池获取一个数据库连接
    with db_connection_pool.getconn() as conn:
        # 创建数据库游标对象，with 语句确保游标正确释放
        with conn.cursor() as cursor:
            # 测试SQL
            cursor.execute("SELECT 1")
            # 获取查询结果，fetchone() 获取查询结果的第一行
            # 预期结果：(1,) - 包含数字1的元组
            result = cursor.fetchone()
            # 验证结果
            if result != (1,):
                raise ConnectionPoolError("The connection pool test query fails and returns an abnormal result")
    # True表示连接池状态良好，连接正常、查询执行、结果正确
    return True


# ============================================= 周期性监控连接池状态 =============================================
def monitor_connection_pool(db_connection_pool: ConnectionPool, interval: int=60):
    """
    周期性检查连接池状态，记录可用连接数和异常情况，提前预警
    参数：
        db_connection_pool 数据库连接池
        interval 监控间隔，每隔60秒查询一下
    """
    # 监控函数
    def _monitor():
        # 监控条件：只要连接池未关闭就监控，连接池关闭，自动退出
        while not db_connection_pool.closed:
            try:
                # 获取连接池的统计信息，返回使用情况字典：
                # connections_in_use：当前活跃连接数
                # connections_idle：空闲连接数
                # total_requests：总连接请求数
                states = db_connection_pool.get_stats()

                # 提取活跃连接数，如果key不存在则使用0
                active = states.get("connections_in_use", 0)
                # 获取连接池配置的最大连接数
                total = db_connection_pool.max_size
                # 记录日志：格式化输出：显示"当前使用/总容量"格式
                logger.info(f"Connection db_connection_pool status: {active}/{total} connections in use")

                # 预警阈值：80%使用率触发警告
                if active >= total * 0.8:
                    logger.warning(f"Connection db_connection_pool nearing capacity: {active}/{total}")

            except Exception as e:
                logger.error(f"Failed to monitor connection db_connection_pool: {e}")
            # 监控间隔 60 秒
            time.sleep(interval)
    # 创建监控线程：指定执行的函数，设置为守护线程，主程序退出时自动结束
    monitor_thread = threading.Thread(target=_monitor, daemon=True)
    # 启动线程
    monitor_thread.start()
    return monitor_thread


# ===== RAG系统的核心流程节点 =====
# ============================================= Agent：智能分诊与决策 =============================================
def agent(state:MessagesState, config: RunnableConfig, *, store: BaseStore, llm_chat, tool_config: ToolsConfig) -> dict:
    """
    RAG工作的决策中心，分析用户意图后决定后续的处理路径
    参数：
        state: 当前对话的状态
        config: 运行时配置（包含用户的Id等）
        store: 数据存储的实例（用于记忆管理）
        llm_chat: 对话模型
        tool_config: 工具配置实例 

    返回结果：更新后的对话状态
    """
    # 记录日志
    logger.info("Agent processing user query!")

    try:
        # 从当前对话中，提取用户的最后一条消息
        question = state["messages"][-1]
        logger.info(f"User Question: {question}")

        # 获取用户的记忆信息
        user_info = store_memory(question, config, store)
        # 过滤消息，返回最后5条或者不足5条的全部内容
        messages = filter_messages(state["messages"])

        # 绑定工具到LLM，并创建处理链
        llm_chat_with_tool = llm_chat.bind_tools(tool_config.get_tools())
        agent_chain = create_chain(llm_chat_with_tool, Config.prompt_template_text_agent)

        # 执行agent, 进行用户问题的意图识别
        response = agent_chain.invoke({"question": question, "messages": messages, "userInfo": user_info})
        return {"messages": [response]}

    except Exception as e:
        logger.error(f"Error in agent processing: {e}")
        return {"messages": [{"role":"system", "content":"An error was Agent processing the request"}]}

# ============================================= 召回文档相关性评分 =============================================
def grade_documents(state: MessagesState, llm_chat) -> dict:
    """
    评估检索到的文档内容与问题的相关性，并将评分结果存储在会话状态中
    参数：
        state: 当前对话状态，包含消息历史
    返回结果：
        dict 更新后的状态，包含评分结果
    """
    # 记录日志
    logger.info("Grading documents for relevance!")
    # 判断消息状态
    if not state.get("messages"):
        logger.error("Messages state is empty!")
        return {
            "messages": [{"role":"system", "content":"The status is empty and cannot be scored"}],
            "relevance_score": None
        }
    
    try:
        # 获取用户的最新问题
        question = get_latest_question(state)
        # 获取最后一条消息作为上下文（因为调用工具输出的内容写到state的最新消息中）
        context = state["messages"][-1].content
        # 日志记录信息
        logger.info(f"Evaluating relevance:\nQuestion:{question}\nContext:{context}")

        # 创建评分处理链
        grade_chain = create_chain(llm_chat, Config.prompt_template_text_grade, DocumentRelevanceScore)
        # 执行评分处理链获取评分结果
        scored_result = grade_chain.invoke({"question":question, "context":context})
        
        # 获取评分结果
        score = scored_result.binary_score
        logger.info(f"Documents relevance score:{score}")

        # 返回更新后的状态
        return {
            "messages": state["messages"], # 保持消息不变
            "relevance_score": score # 存储评分结果
        }

    except (IndexError, KeyError) as e:
        logger.error(f"Message access error: {e}")
        return {
            "messages": [{"role":"system", "content":"Documents cannot be graded"}],
            "relevance_score": None
        }
    except Exception as e:
        logger.error(f"Unexpected error in grading: {e}")
        return {
            "messages": [{"role":"system", "content":"Documents cannot be graded"}],
            "relevance_score": None
        }

# ============================================= 用户 query 重写 =============================================
def rewrite(state: MessagesState, llm_chat) -> dict:
    """
    重写用户的query，以改进检索匹配的结果
    参数： 
        state: 当前对话的状态
        llm_chat: 话对模型
    返回值：更新后的对话状态字典
    """
    # 记录日志
    logger.info("Rewriting Query!")

    try:
        # 获取用户的最新问题
        question = get_latest_question(state)
        # 创建重写处理链
        rewrite_chain = create_chain(llm_chat, Config.prompt_template_text_rewrite)
        # 执行重写链，生成新的查询
        response = rewrite_chain.invoke({"question": question})
        # 记录新的查询
        logger.info(f"rewrited question: {response}")

        # 统计重写次数
        rewrite_count = state.get("rewrite_count", 0) + 1
        logger.info(f"Rewrite count: {rewrite_count}")

        # 返回更新后的对话状态
        return {
            "messages": [response],
            "rewrite_count": rewrite_count
        }
    
    except (IndexError, ValueError) as e:
        logger.error(f"Message access error in rewrite: {e}")
        return {"messages": [{
            "role":"system", 
            "content":"Query cannot be rewritten"
        }]}


# ============================================= LLM 生成回复 =============================================
def generate(state:MessagesState, llm_chat) -> dict:
    """
    基于工具返回的内容生成最终的回复。
    参数：
        state：当前对话状态
        llm_chat: 对话模型
    返回值：更新后的消息状态字典
    """
    # 记录日志
    logger.info("Generating final response!")

    try:
        # 获取用户的最新问题
        question = get_latest_question(state)
        # 获取最后一条消息作为上下文
        context = state["messages"][-1].content
        # 创建生成处理链
        generate_chain = create_chain(llm_chat, Config.prompt_template_text_generate)
        # 执行生成处理链，得到最终回复
        response = generate_chain.invoke({"context":context, "question": question})
        # 记录最终生成回复
        logger.info(f"generated final response: {response}")

        # 返回更新后的对话状态
        return {"messages": [response]}
    
    except (IndexError, ValueError) as e:
        logger.error(f"Message access error in generate: {e}")
        return {"messages": [{
            "role":"system", 
            "content":"llm_chat unable to generate a response"
        }]}

# ============================================= 调用工具后的下一步路由 =============================================
def route_after_tools(state:MessagesState, tool_config:ToolsConfig) -> Literal["generate", "grade_documents"]:
    """
    根据工具调用的结果动态决定下一步的路由，使用配置字典支持多工具并包含容错处理
    参数：
        state: 当前对话状态，包含消息历史和可能的工具调用结果
        tool_config: 工具配置参数
    
    返回值：
        Literal["generate", "grade_documents"] 下一步的目标节点，只是能二选一
    """
    # 检查状态是否包含消息列表，若为空则记录错误并默认路由到generate
    if not state.get("messages") or not isinstance(state["messages"], list):
        # 记录错误日志
        logger.error("Messages state is empty or invalid, defaulting rout to generate.")
        return "generate"

    try:
        # 获取消息状态中的最后一条消息，用于判断工具调用的来源
        last_message = state["messages"][-1]
        # 检查消息是否有 name 属性， 若无则路由到 generate
        if not hasattr(last_message, "name") or last_message.name is None:
            logger.info("Last message has no name attribute, routing to generate")
            return "generate"
        
        # 检查消息是否来自已经注册的工具
        tool_name = last_message.name
        # 判断工具的名称是否在工具列表中
        if tool_name not in tool_config.get_tool_names():
            # 记录日志
            logger.info(f"Unknown tool : {tool_name}, routing to generate")
            return "generate"
        
        # 根据配置字典决定路由，若无配置则默认路由的generate
        target = tool_config.get_tool_routing_config().get(tool_name, "generate")
        logger.info(f"Tool {tool_name} routed to {target} based on config.")
        return target

    except IndexError:
        # 捕获消息列表为空或索引错误的异常，记录错误并默认路由到 generate
        logger.error("No messages available in state, defaulting rout to generate.")
        return "generate"
    except AttributeError:
        # 捕获消息对象属性访问错误的异常，记录错误并默认路由到 generate
        logger.error("Invalid message object, defaulting rout to generate")
        return "generate"
    except Exception as e:
        # 捕获其他未预期的异常，记录详细错误信息并默认路由到 generate
        logger.error(f"Unexpected error in route_after_tools: {e}, defaulting rout to generate")
        return "generate"
    

# ============================================= 文档相关性评分的下一步路由 =============================================
def route_after_grade(state:MessagesState) -> Literal["generate","rewrite"]:
    """
    根据状态中的评分结果决定下一步路由，包含增强的状态检验和容错处理
    参数：
        state: 当前对话的状态，预期包含 messages 和 relevance_score 字段
    返回结果：
        Literal["generate","rewrite"] 下一步路由的节点，必须是其中之一
    """
    # 检查状态是否为有效字典，若无效则记录错误并默认路由到 rewrite
    if not isinstance(state, dict):
        logger.error("State is not a valid dictionary, defualting rout to rewrite")
        return "rewrite"
    
    # 检查状态是否包含 messages 字段，若缺失则记录错误并且默认路由到 rewrite
    if "messages" not in state or not isinstance(state["messages"], (list, tuple)):
        logger.error("State missing valid messages field, defaulting rout to rewrite")
        return "rewrite"
    
    # 检查 messages 是否为空，若为空则记录错误并默认路由到 rewrite
    if not state["messages"]:
        logger.error("Messages list is empty, defaulting rout to rewrite")
        return "rewrite"
    
    # 获取状态中的 relevance_score 若不存在则返回 None
    relevance_score = state.get("relevance_score")
    # 获取状态中的 rewrite_count
    rewrite_count = state.get("rewrite_count", 0)
    logger.info(f"Routing based on relevance_score: {relevance_score}, rewrite_count: {rewrite_count}")

    # 如果重写次数超过3次，强制路由到 generate
    if rewrite_count >= 3:
        logger.info("Max rewrite limit reached, proceeding to generate")
        return "generate"
    

    # 验证文档相关性评分
    try:
        # 检查 relevance_score 是否为有效字符串，若不是则视为无效评分
        if not isinstance(relevance_score, str):
            logger.warning(f"Invalid relevance_score type: {type(relevance_score)}, defaulting rout to rewrite")
            return "rewrite"
        
        # 如果评分结果为相关 "Yes", 表示文档相关，路由到 generate 节点
        if relevance_score.lower() == "yes":
            logger.info("Documents are relevant, proceeding rout to generate")
            return "generate"
        
        # 如果评分结果为 "no" 或其他值（包括空字符串），路由到 rewrite 节点
        logger.info("Documents are not relevant or scoring faild, proceeding rout to rewrite")
        return "rewrite"
    
    except AttributeError:
        # 捕获 relevance_score 不支持 lower() 方法的异常，默认路由到 rewrite
        logger.error("relevance_score is not a string or is None, defaulting rout to rewrite")
        return "rewrite"
    except Exception as e:
        # 捕获其他为预期的异常，记录详细的错误信息并默认路由到 rewrite
        logger.error(f"Unexpected error in route_after_grade: {e}, defaulting to rewrite")
        return "rewrite"

# ============================================= 状态图可视化，并保存 =============================================
def save_graph_visualization(graph: StateGraph, filename: str="graph.png") -> None:
    """
    将整个RAG流程可视化，并保存为png图片
    参数： 
        graph 状态图实例
        filename png文件的保存路径
    """
    try:
        # 二进制模式写入文件
        with open(filename, "wb") as f:
            # 将状态图转换为 Mermaid 格式的png，并写入文件
            f.write(graph.get_graph().draw_mermaid_png())
        # 记录保存成功的日志
        logger.info(f"Graph visualization saved as {filename}")
    except IOError as e:
        logger.warning(f"Faild to save graph vidsalization: {e}")


# ============================================= 创建并配置状态图 =============================================
def create_graph(db_connection_pool: ConnectionPool, llm_chat, llm_embedding, tool_config: ToolsConfig) -> StateGraph:
    """
    使用workflow串联所有事件节点（Agent、tool_calls、grade_document、rewrite、generate），形成完整的 graph（完整的系统功能）
    参数：
        db_connection_pool: 数据库连接池
        llm_chat：对话模型
        llm_embedding： 嵌入的向量模型
        tool_config: 工具配置参数
    
    返回值：
        stategraph 编译后的状态图
    
    异常：
        ConnectionPoolError 数据库连接池未初始化异常或者状态异常
    
    """

    # 检查连接池是否为None或者未打开
    if db_connection_pool is None or db_connection_pool.closed:
        logger.error("Connection db_connection_pool is None or closed.")
        raise ConnectionPoolError("The database connection pool is not initialized or is closed.")

    # 验证数据库连接池状态
    try:
        # 获取当前活动连接数和最大连接数
        active_connections = db_connection_pool.get_stats().get("connections_in_use", 0)
        max_connections = db_connection_pool.max_size

        # 校验是否有可用链接
        if active_connections >= max_connections:
            logger.error(f"Connection db_connection_pool exhausted: {active_connections} / {max_connections} connections in use.")
            raise ConnectionPoolError("The connection pool is exhausted and there are no connections available.")
        
        # 测试连接池
        if not test_connection(db_connection_pool):
            raise ConnectionPoolError("The database connection pool test connection failed.")
        
        # 记录日志信息
        logger.info("Connection db_connection_pool status: OK, test connection successful.")
    # 捕获操作异常
    except OperationalError as e:
        logger.error(f"DataBase operational error during connection test:{e}")
        raise ConnectionPoolError(f"The connection pool test failed, may have been turned off, or timed out : {str(e)}")
    # 捕获为预期的异常
    except Exception as e:
        logger.error(f"Faild to verify connection db_connection_pool status : {e}")
        raise ConnectionPoolError(f"Unable to verify connection pool status : {str(e)}")


    # 单次对话存储，防止系统崩溃，丢失信息。通过检查点可以回溯（类型临时保存）
    try:
        # 创建Postgres检查点，并保存实例
        checkpointer = PostgresSaver(db_connection_pool)
        # 初始化检查点，会创建检查点相关的表
        checkpointer.setup()
    except Exception as e:
        logger.error(f"Faild to setup PostgresSaver:{e}")
        raise ConnectionPoolError(f"Checkpoint initialization failed:{str(e)}")
    
    # 存储历史会话记录（长期存储在数据库中）
    try:
        # 创建Postgres存储实例，指定嵌入维度和函数
        store = PostgresStore(db_connection_pool, index={"dims":1536, "embed": llm_embedding})
        # 初始化存储，会创建存储数据相关的表
        store.setup()
    except Exception as e:
        logger.error(f"Failed to setup PostgresStore:{e}")
        raise ConnectionPoolError(f"Storage initialization failed : {str(e)}")
    
    # 创建状态图实例workflow，使用MessagesState作为状态类型，使用workflow串联所有事件节点
    """
    workflow 是基于 StateGraph 状态图类 实例化的
    """
    workflow = StateGraph(MessagesState)
    # 添加 Agent 节点
    workflow.add_node("agent", lambda state, config: agent(state, config, store=store, llm_chat=llm_chat, tool_config=tool_config))
    # 添加调用工具节点，使用并行工具节点
    workflow.add_node("call_tools", ParallelToolNode(tool_config.get_tools(), max_workers=5))
    # 添加重写节点
    workflow.add_node("rewrite", lambda state: rewrite(state, llm_chat=llm_chat))
    # 添加生成节点
    workflow.add_node("generate", lambda state: generate(state, llm_chat=llm_chat))
    # 添加文档相关性评分节点
    workflow.add_node("grade_documents", lambda state: grade_documents(state, llm_chat=llm_chat))
    """
    关于在添加节点和边时，是否需要使用 lmbda 函数的说明：
        - 如果调用的节点函数，所需要的参数与 StateGraph 所需要的参数（state,config）正好匹配，则不需要 lmbda 适配参数
        - 否则，则需要 lmbda 函数适配参数
    """
    # 添加从起始到Agent的边
    workflow.add_edge(START, end_key="agent")
    # 添加代理的条件边，根据识别意图后要调用的工具名称决定下一步路由
    workflow.add_conditional_edges(source="agent", path=tools_condition, path_map={"tools":"call_tools", END:END})
    # 添加检索的条件边，根据工具调用的结果动态决定下一步路由
    workflow.add_conditional_edges(source="call_tools", path=lambda state:route_after_tools(state, tool_config), path_map={"generate":"generate", "grade_documents":"grade_documents"})
    # 添加检索的条件边，根据状态中的评分结果决定下一步路由
    workflow.add_conditional_edges(source="grade_documents", path=route_after_grade, path_map={"generate":"generate","rewrite":"rewrite"})
    # 添加从生成到结束的边
    workflow.add_edge(start_key="generate", end_key=END)
    # 添加从重写到代理的边
    workflow.add_edge(start_key="rewrite", end_key="agent")

    # 编译状态图，绑定检查点和存储
    """
    compile的作用：
        - 检查所有节点是否已经定义；
        - 检查所有的边是否已经连接；
        - 检查是否有无法到达的节点；
        - 条件边的返回值是否在path_map中定义
    
    经过compile后的graph才能：
        - 执行状态转换
        - 保存检查点
        - 处理用户输入
        - 管理状态变化

    """
    return workflow.compile(checkpointer=checkpointer, store=store)

# ============================================= 定义响应函数 =============================================
def graph_response(graph: StateGraph, user_input: str, config: dict, tool_config: ToolsConfig) -> None:
    """
    处理用户的输入，并输出响应内容，支持区分是工具的输出还是大模型的输出，支持多工具。
    参数：
        graph 状态图实例
        user_input 用户的输入
        config 运行时配置
    """
    try:
        # 启动状态图流，处理用户输入
        events = graph.stream({"messages": [{"role":"user", "content": user_input}], "rewrite_count": 0}, config)
        # 遍历事件流
        for event in events:
            # 遍历事件中的值
            for value in event.values():
                # 检查是否有有效消息
                if "messages" not in value or not isinstance(value["messages"], list):
                    logger.warning("No valid messages in response")
                    continue

                # 获取最后一条消息
                last_message = value["messages"][-1]

                # 检查消息是否包含工具调用
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    # 遍历工具调用
                    for tool_call in last_message.tool_calls:
                        # 检查工具调用是否为字典且包含名称
                        if isinstance(tool_call, dict) and "name" in tool_call:
                            # 记录工具调用日志
                            logger.info(f"Calling tool: {tool_call['name']}")
                    # 跳过本次循环
                    continue
                
                # 检查消息是否有内容
                if hasattr(last_message, "content"):
                    content = last_message.content
                    # 情况1：工具输出（动态检查工具名称）
                    if hasattr(last_message, "name") and last_message.name in tool_config.get_tool_names():
                        tool_name = last_message.name
                        print(f"工具输出： [{tool_name}]:{content}")

                    # 情况2：大模型输出（非工具消息）
                    else:
                        print(f"assistant:{content}")
                else:
                    # 如果消息没有内容，可能是中间状态
                    logger.info("Message has no content, skipping")
                    print("assistant: 未收到相关回复！")

    except ValueError as ve:
        logger.error(f"Value error in response processing: {ve}")
        print("assistant: 处理响应时发生值错误！")

    except Exception as e:
        logger.error(f"Error processing response: {e}")
        print("assistant: 处理响应时发生未知错误！")

# ============================================= 主函数 =============================================
def main():
    """
    主函数，初始化，并运行聊天机器人
    """
    # 初始化数据库连接池为 None
    db_connection_pool = None
    try:
        # 调用 get_llm() 函数，初始化chat模型实例和Embedding模型实例
        llm_chat, llm_embedding = get_llm(Config.llm_type)
        # 获取工具列表
        tools = get_tools(llm_embedding)
        # 创建 ToolConfig 实例
        tool_config = ToolsConfig(tools)
        # 定义数据库连接参数，自动提交且无预准备阈值，5秒超时
        connection_Kwargs = {"autocommit": True, "prepare_threshold": 0, "connect_timeout": 5}
        # 创建数据库连接池，最大连接数20，最小保持2个活跃连接，从池中获取连接的最大等待时间10秒
        db_connection_pool = ConnectionPool(conninfo=Config.db_uri, max_size=20, min_size=2, kwargs=connection_Kwargs, timeout=10)

        # 打开连接池
        try:
            db_connection_pool.open()
            logger.info("DataBase connection pool initialized")
            logger.debug("DataBase connection pool initialized")

        except Exception as e:
            logger.error(f"Failed to open connection pool: {e}")
            raise ConnectionPoolError(f"无法打开数据库连接池：{str(e)}")
        
        # 启动连接池监控，监控线程为守护线程，随主线程退出而停止，无需引用自动在后台执行。
        monitor_thread = monitor_connection_pool(db_connection_pool, interval=60)

        # 创建状态图
        try:
            graph = create_graph(db_connection_pool, llm_chat, llm_embedding, tool_config)

        except ConnectionPoolError as e:
            logger.error(f"Graph creation failed:{e}")
            print(f"数据库连接池错误：{str(e)}")
            # 程序异常终止，返回错误代码给操作系统
            sys.exit(1)
        
        # 保存状态图可视化，不想生成则注释掉
        save_graph_visualization(graph)

        # 输出聊天机器人准备就绪
        print("聊天机器人准备就绪！输入 'quit' 'exit' 或 'q' 结束对话。")
        # 定义运行时配置，包含线程Id和用户Id
        config = {"configurable":{"thread_id":"1", "user_id":"1"}}

        # 进入主循环
        while True:
            # 获取用户输入并去除首位空白符
            user_input = input("User: ").strip()
            # 检查是否退出
            if user_input.lower() in ['quit','exit','q']:
                print("再见！")
                break

            # 检查输入是否为空
            if not user_input:
                print("请输入聊天内容！")
                continue
            
            # 处理用户输入并选择是否流式输出响应内容
            graph_response(graph, user_input, config, tool_config)

    except ConnectionPoolError as e:
        # 捕获连接池相关异常
        logger.error(f"Connection pool error: {e}")
        print(f"数据库连接池错误：{str(e)}")
        sys.exit(1)

    except RuntimeError as e:
        # 捕获其他运行时错误
        logger.error(f"Initialization error: {e}")
        print(f"初始化失败：{str(e)}")
        sys.exit(1)

    except KeyboardInterrupt:
        # 捕获键盘中断
        print(f"\n被用户打断，再见！")

    except Exception as e:
        # 捕获未预期的其他异常
        logger.error(f"Unexpected error: {e}")
        print(f"发生未知错误：{str(e)}")
        sys.exit(1)

    finally:
        # 清理资源
        if db_connection_pool and not db_connection_pool.closed:
            db_connection_pool.close()
            logger.info("DataBase connection pool closed")


# 检查是否为主模块运行
if __name__ == "__main__":
    # 调用主函数
    main()