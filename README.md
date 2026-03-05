# 中医智能问答助手 (TCM Intelligent Inquiry Assistant)

基于 RAG (Retrieval-Augmented Generation) 架构的中医智能问答系统，专门用于处理健康档案文档的智能查询和问答。

## 项目概述

本项目是一个融合了传统中医理论与现代 AI 技术的智能问答助手，通过 RAG 技术实现对中医健康档案文档的高效检索和智能问答。系统支持中英文 PDF 文档处理、向量化存储、相似度检索和 LLM 生成回复的完整流程。

## 核心特性

- **RAG 架构**: 检索增强生成，确保回答的准确性和可追溯性
- **多 LLM 支持**: 支持 OpenAI、Qwen (通义千问)、OneAPI、Ollama 四种大语言模型
- **中英文文档处理**: 支持中英文 PDF 文档的解析、分块和向量化
- **智能分诊 Agent**: 基于 LangGraph 的工作流引擎，实现智能意图识别和工具调用
- **文档相关性评分**: 自动评估检索文档与问题的相关性，支持查询重写优化
- **Web UI 界面**: 基于 Gradio 的用户界面，支持用户注册、登录和会话管理
- **RESTful API**: 兼容 OpenAI 格式的聊天 API 接口，支持流式和非流式响应
- **持久化存储**: 基于 ChromaDB 的向量存储和 PostgreSQL 的会话/检查点存储

## 系统架构

### 整体架构（RAG 流程）

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  文档处理   │ -> │  向量化     │ -> │  检索       │ -> │  生成       │
│  PDF 解析    │    │  Embedding  │    │  相似度匹配 │    │  LLM 回答   │
│  文本分块   │    │  向量存储   │    │  返回结果   │    │  格式化输出 │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

### RAG 工作流节点

```
START -> Agent -> call_tools -> grade_documents -> generate -> END
                           |                      ^
                           +-> rewrite -----------+
```

1. **Agent 节点**: 智能分诊与决策，分析用户意图
2. **call_tools 节点**: 并行执行工具调用（向量检索、计算器）
3. **grade_documents 节点**: 文档相关性评分（yes/no）
4. **rewrite 节点**: 查询重写机制（最多 3 次）
5. **generate 节点**: 基于上下文生成最终回复

## 目录结构

```
tcm-master-1.0/
├── core/                    # 核心业务逻辑
│   ├── app.py              # 主程序入口
│   ├── ragAgent.py         # RAG Agent 核心实现（LangGraph 工作流）
│   ├── vectorSave.py       # 向量化存储和检索
│   └── webUI.py            # Gradio Web 界面
├── utils/                   # 工具模块
│   ├── config.py           # 统一配置管理
│   ├── llms.py             # LLM 模型配置和初始化
│   ├── tools_config.py     # Agent 工具配置
│   ├── pdfSplitTest_Ch.py  # 中文 PDF 处理和分块
│   └── pdfSplitTest_En.py  # 英文 PDF 处理和分块
├── prompts/                 # 提示词模板
│   ├── text_agent_prompt_template.txt    # Agent 智能分诊提示词
│   ├── text_grade_prompt_template.txt    # 文档相关性评分提示词
│   ├── text_rewrite_prompt_template.txt  # 查询重写提示词
│   └── text_generate_prompt_template.txt # 回复生成提示词
├── chromadb/                # ChromaDB 向量数据库存储（已生成）
├── data/nltk_data/          # NLTK 数据（分词器）
├── input/                   # 输入 PDF 文件目录
├── log_file/                # 日志文件目录（运行时生成）
├── .gitignore               # Git 忽略配置
├── CLAUDE.md                # Claude Code 配置指南
└── README.md                # 项目说明文档
```

## 快速开始

### 环境要求

- Python 3.9+
- 支持以下 LLM 提供商之一：
  - OpenAI API
  - 阿里云 DashScope (通义千问)
  - OneAPI
  - Ollama (本地部署)

### 安装依赖

```bash
pip install chromadb openai langchain-openai langchain-chroma nltk pdfminer.six
pip install langgraph psycopg2 psycopg-pool fastapi uvicorn gradio requests
pip install concurrent-log-handler tenacity langgraph-checkpoint-postgres
```

### 配置环境变量

创建 `.env` 文件并配置 API 密钥：

```bash
# OpenAI 配置
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your-api-key

# 通义千问配置
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=your-api-key

# OneAPI 配置
ONEAPI_BASE_URL=http://139.224.72.218:3000/v1
ONEAPI_API_KEY=your-api-key

# Ollama 配置 (本地部署，无需 API Key)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_API_KEY=ollama

# 数据库配置 (可选)
DB_URI=postgresql://username:password@localhost:5432/postgres
```

### 运行步骤

#### 1. 文档向量化和存储

```bash
# 编辑 core/vectorSave.py 配置输入文件
# 设置 text_language = "Chinese" 或 "English"
# 设置 input_pdf = 您的 PDF 文件路径

python core/vectorSave.py
```

#### 2. 启动服务（前后端一体化）

```bash
uv run app.py
# 后端服务：http://localhost:8012
# 前端界面：http://localhost:7860
```

#### 3. 单独启动后端 API 服务（可选）

```bash
python core/main.py
# 服务默认运行在 http://localhost:8012
```

#### 4. 单独启动 Web UI（可选）

```bash
python core/webUI.py
# Web UI 默认运行在 http://localhost:7860
```

#### 5. 测试 LLM 初始化

```bash
python utils/llms.py
```

## API 接口

### 聊天完成接口

```http
POST /v1/chat/completions
Content-Type: application/json

{
  "messages": [
    {"role": "user", "content": "张三九的基本信息是什么？"}
  ],
  "stream": true,
  "userId": "user123",
  "conversationId": "conv456"
}
```

### 响应格式

**非流式响应：**
```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1234567890,
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "张三九，男，45 岁..."
      },
      "finish_reason": "stop"
    }
  ]
}
```

**流式响应：**
```
data: {"id":"chatcmpl-xxx","choices":[{"delta":{"content":"张"},"index":0}]}
data: {"id":"chatcmpl-xxx","choices":[{"delta":{"content":"三"},"index":0}]}
...
data: {"id":"chatcmpl-xxx","choices":[{"delta":{},"finish_reason":"stop","index":0}]}
```

## 配置说明

### LLM 模型配置 (utils/llms.py)

| 提供商 | 聊天模型 | Embedding 模型 |
|--------|----------|---------------|
| OpenAI | gpt-4o | text-embedding-3-small |
| Qwen | qwen-max | text-embedding-v1 |
| OneAPI | qwen-max | text-embedding-v |
| Ollama | qwen2.5:32b | bge-m3:latest |

### 系统配置 (utils/config.py)

```python
# ChromaDB 配置
chroma_db_dir = "chromadb"
chroma_collection_name = "tcm-assistant"

# LLM 类型选择
llm_type = "qwen"  # openai / qwen / oneapi / ollama

# API 服务配置
host = "0.0.0.0"
port = 8012
```

### PDF 处理配置

```python
# 中文 PDF
text_language = "Chinese"
input_pdf = "input/健康档案.pdf"

# 英文 PDF
text_language = "English"
input_pdf = "input/document.pdf"

# 指定页码（可选）
page_numbers = [0, 1, 2]  # None 表示全部页码
```

## 技术栈

- **RAG 框架**: LangChain, LangGraph
- **向量数据库**: ChromaDB
- **LLM 接入**: OpenAI API 兼容格式
- **Web 框架**: FastAPI (后端), Gradio (前端)
- **PDF 解析**: pdfminer.six
- **文本分词**: NLTK
- **数据库**: PostgreSQL (会话存储/检查点)
- **日志**: concurrent-log-handler

## 功能模块说明

### 1. 向量数据库模块 (core/vectorSave.py)

- `MyVectorDBConnector`: 向量数据库连接器
- `generate_vectors()`: 批量向量生成
- `get_embeddings()`: 统一向量获取接口

### 2. RAG Agent 模块 (core/ragAgent.py)

- `StateGraph`: 基于 LangGraph 的状态图工作流
- `ParallelToolNode`: 并行工具执行节点
- `ToolsConfig`: 工具配置和路由管理
- 核心节点：agent, call_tools, grade_documents, rewrite, generate

### 3. 配置管理 (utils/config.py)

- `Config` 类：集中管理所有系统配置
- 包含数据库、向量库、日志、LLM、API 等配置

### 4. LLM 配置 (utils/llms.py)

- `initialize_llm()`: 统一的 LLM 初始化接口
- `get_llm()`: 带错误处理的 LLM 获取函数
- 支持 Chat 和 Embedding 两种模型类型

### 5. Agent 工具 (utils/tools_config.py)

- `get_tools()`: 创建 Agent 可调用工具列表
- 向量检索工具：基于 ChromaDB 的健康档案查询
- 计算器工具：基本数学运算

### 6. PDF 处理模块

- `pdfSplitTest_Ch.py`: 中文 PDF 解析和文本分块（按中文标点断句）
- `pdfSplitTest_En.py`: 英文 PDF 解析和文本分块（按 NLTK 分句）

### 7. Web UI 模块 (core/webUI.py)

- 用户注册和登录功能
- 多会话管理和历史记录
- 实时流式聊天界面
- 与后端 API 的 HTTP 通信

## 提示词模板

| 模板文件 | 用途 |
|----------|------|
| text_agent_prompt_template.txt | Agent 智能分诊意图识别 |
| text_grade_prompt_template.txt | 文档相关性二元评分 |
| text_rewrite_prompt_template.txt | 用户查询重写优化 |
| text_generate_prompt_template.txt | 最终回复生成 |

## 注意事项

1. **敏感信息保护**: 确保 `.env` 文件和 API 密钥不被提交到版本控制
2. **向量数据库**: 首次运行需要先执行向量化存储流程
3. **数据库连接**: PostgreSQL 为可选依赖，用于会话持久化和检查点
4. **文档格式**: 目前仅支持 PDF 格式文档（中英文）
5. **重写次数限制**: 查询重写最多执行 3 次，防止无限循环

## 许可证

本项目仅供学习和研究使用。
