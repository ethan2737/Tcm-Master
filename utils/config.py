"""
步骤1

文件名: config.py
描述: 系统统一配置管理文件，集中管理所有系统配置参数和常量定义
核心功能：
    - 提示词模板文件路径定义
    - 数据库连接参数管理
    - 向量数据库配置
    - 日志系统参数设置
    - LLM模型配置
    - API服务地址和端口配置
"""

import os
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 统一配置管理类，集中管理所有系统常量
class Config:
    # ===================== 提示词模板文件路径 =====================
    # agent 智能分诊助手提示词模板
    prompt_template_text_agent = "prompts/text_agent_prompt_template.txt"
    # 文档相关性评分提示词模板
    prompt_template_text_grade = "prompts/text_grade_prompt_template.txt"
    # 查询重写优化提示词模板
    prompt_template_text_rewrite = "prompts/text_rewrite_prompt_template.txt"
    # LLM生成回复提示词模板
    prompt_template_text_generate = "prompts/text_generate_prompt_template.txt"

    # ===================== ChromaDB 配置 =====================
    # ChromaDB 数据库存储路径（项目根目录下的 chromadb 文件夹）
    chroma_db_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chromadb")
    # 向量数据库集合名称
    chroma_collection_name = "tcm-assistant"

    # ===================== 日志系统配置 =====================
    # 日志文件存储路径（项目根目录下的 documents/logs_file 文件夹）
    log_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "documents", "logs_file", "app.log")
    # 单个日志文件最大大小（字节）
    log_file_max_bytes = 5 * 1024 * 1024  # 5 MB
    # 保留的日志文件备份数量
    log_file_backup_count = 3

    # ===================== PostgreSQL 数据库配置 =====================
    # 数据库链接字符串，优先从环境变量获取，否则使用默认值
    db_uri = os.getenv("DB_URI", "postgresql://admin:123456@localhost:15432/tcm-assistant?sslmode=disable")


    # ===================== LLM 模型配置 =====================
    # LLM 类型
    llm_type = "qwen"

    
    # ===================== API 服务配置 =====================
    # API 服务监听地址
    host = "0.0.0.0"
    # API 服务监听端口
    port = 8012