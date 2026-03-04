"""
步骤3

集中管理Agent可以调用的工具
目前提供两个工具：
    - 向量检索工具：基于ChromaDB的向量检索
    - 计算器工具：执行基本的数学运算

"""

# 导入所需模块和类
from langchain_chroma import Chroma # 导入Chroma向量数据库
from langchain.tools.retriever import create_retriever_tool # 导入检索工具
from langchain_core.tools import tool # 导入工具装饰器
from utils.config import Config # 导入配置类

# 创建并返回工具列表
def get_tools(llm_embedding) -> list:
    """
    创建并返回Agent可调用的工具列表
    参数:
        llm_embedding: 嵌入模型实例，用于初始化向量存储
    返回:
        list: 包含工具实例的列表
    """
    # 初始化Chroma向量数据库
    vectorstore = Chroma(
        persist_directory=Config.chroma_db_dir,
        collection_name=Config.chroma_collection_name,
        embedding_function=llm_embedding
    )

    # 将向量存储转换为检索器，并创建检索工具
    retriever = vectorstore.as_retriever()

    # 创建检索器工具
    retriever_tool = create_retriever_tool(
        retriever=retriever,
        name="向量检索工具",
        description="这是健康档案查询工具，搜索并返回有关用户的健康档案信息。"
    )

    # 自定义 计算器 工具
    @tool
    def multiply(a: float, b: float) -> float:
        """
        计算器工具：计算两个数字的乘积，并返回结果
        参数:
            a (float): 第一个数字
            b (float): 第二个数字
        返回:
            float: 两个数字的乘积
        """
        return a * b

    # 返回工具列表
    return [retriever_tool, multiply]