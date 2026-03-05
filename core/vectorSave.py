"""
步骤6
将处理好的chunk片段做向量化，然后持久化存入向量数据库chromaDB

"""
import os
import logging
import chromadb
import uuid
from openai import OpenAI
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from utils import pdfSplitTest_Ch
from utils import pdfSplitTest_En
from utils.llms import initialize_llm
from utils.config import Config

# 设置日志模板
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# 设置测试文本类型 中文 或者 英文
# text_language = "Chinese"
# input_pdf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input", "健康档案.pdf")
text_language = "English"
input_pdf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input", "deepseek-v3-1-4.pdf")


# 指定文件中待处理的页码，全部页码则填None
# page_numbers = [0, 3]
page_numbers = None 


# 使用 initialize_llm() 函数获取统一的Embedding 实例
# 定义全局变量，缓存 Embedding 实例
_embedding_cache = None


def get_embeddings(texts):
    """
    使用统一配置获取文本的向量
    参数：text 待向量化的文本列表
    返回：向量列表
    """
    global _embedding_cache
    try:
        # 如果缓存为空，则初始化 Embedding 实例
        if _embedding_cache is None:
            _, embedding_model = initialize_llm(Config.llm_type)
            _embedding_cache = embedding_model
        
        # 使用缓存的 Embedding 实例生成向量
        embeddings = _embedding_cache.embed_documents(texts)
        return embeddings
    
    except Exception as e:
        logger.error(f"生成向量时出错：{e}")
        return []
    

# 对文本片段按批次进行向量计算
def generate_vectors(data, max_batch_size=25):
    """
    参数：
        data:文本片段数据
        max_batch_size:每个批次最大的片段数

    """
    # 存储计算后的向量列表
    results = []
    # 循环处理数据
    for i in range(0, len(data), max_batch_size):
        # 确定每个批次的数据范围
        batch = data[i : i + max_batch_size]
        # 调用向量生成函数
        response = get_embeddings(batch)
        # 逐一添加如存储列表
        results.extend(response)
    return results


# 封装向量数据库类
class MyVectorDBConnector:
    """
    提供两种方法：
        1.__init__ 初始化向量数据库连接
        2.add_documents 添加文档到向量数据库
        3.search 检索向量数据库
    """
    # __init__ 初始化向量数据库连接
    def __init__(self, collection_name, embedding_fn):
        # 使用config中的配置，如果没有传入参数，则使用默认参数
        self.collection_name = collection_name or Config.chroma_collection_name
        chroma_client = chromadb.PersistentClient(path=Config.chroma_db_dir)
        self.collection = chroma_client.get_or_create_collection(name=self.collection_name)
        self.embedding_fn = embedding_fn
    
    # add_documents 添加文档到向量数据库
    def add_documents(self, documents):
        self.collection.add(
            # 计算出文档中文本数据对应的向量
            embeddings=self.embedding_fn(documents),
            # 文档对应的数据
            documents=documents,
            # 文档的唯一标识，自动生成uuid 128位
            ids=[str(uuid.uuid4()) for i in range(len(documents))]
        )
    
    # 检索向量数据库，返回包含查询结果的对象或列表，这些结果包括最相似的向量及其相关信息
    def search(self, query, top_n):
        """
        参数：
            query:用户的查询文本
            top_n:返回与查询最相似的前n个向量
        """
        try:
            # 计算查询文本的向量，然后将查询文本生成的向量在向量数据库中做相似度匹配
            results = self.collection.query(
                query_embeddings=self.embedding_fn([query]),
                n_results=top_n
            )
            return results
        except Exception as e:
            logger.info(f"检索向量数据库时出错：{e}")
            return []


# 封装文本预处理及灌库方法，提供外部调用
def vectorStoreSave():
    global text_language, input_pdf, page_numbers

    # 测试中文PDF
    if text_language == "Chinese":
        # 获取处理后的文本数据，返回值为划分段落后的文本列表
        paragraphs = pdfSplitTest_Ch.get_paragraphs(
            filename=input_pdf,
            page_numbers=page_numbers,
            min_line_length=1
        )

        # 实例化向量数据库对象,参数为统一配置的集合名称 和 向量处理函数 embedding_fn
        vector_db = MyVectorDBConnector(Config.chroma_collection_name, generate_vectors)
        # 将文本数据、文本数据对应的向量数据 添加到向量数据库中
        vector_db.add_documents(paragraphs)
        # 封装检索接口，测试
        user_query = "张三九的基本信息是什么？"
        # 返回检索出的 3 个相似结果
        search_results = vector_db.search(user_query, 3)
        # 日志输出 匹配到的检索结果
        logger.info(f"检索向量数据库的结果：{search_results}")
    elif text_language == "English":
        # 获取处理后的文本数据，返回值为划分段落后的文本列表
        paragraphs = pdfSplitTest_En.get_paragraphs(
            filename=input_pdf,
            page_numbers=page_numbers,
            min_line_length=1
        )

        # 实例化向量数据库对象,参数为统一配置的集合名称 和 向量处理函数 embedding_fn
        vector_db = MyVectorDBConnector(Config.chroma_collection_name, generate_vectors)
        # 将文本数据、文本数据对应的向量数据 添加到向量数据库中
        vector_db.add_documents(paragraphs)
        # 封装检索接口，测试
        user_query = "deepseek v3 有多少参数？"
        # 返回检索出的 3 个相似结果
        search_results = vector_db.search(user_query, 3)
        # 日志输出 匹配到的检索结果
        logger.info(f"检索向量数据库的结果：{search_results}")

if __name__ == "__main__":
    # 调用测试函数
    vectorStoreSave()
