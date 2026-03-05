"""
步骤5：英文PDF解析与切块
解析与切块逻辑与中文相同

"""
import nltk
import os
import logging
logging.getLogger("pdfminer").setLevel(logging.ERROR)
# 导入PDF处理模块
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
# 导入NLTK的句子分割器
from nltk.tokenize import sent_tokenize

# 下载 punkt/punkt_tab 资源文件，sent_tokenize()函数运行时需要使用这些文件
nltk_data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "nltk_data")
nltk.data.path.append(nltk_data_path)
# 确保所需资源存在
for pkg in ["punkt","punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, download_dir=nltk_data_path)


# 设置日志模板
logging.basicConfig(level=logging.INFO, format="%s(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# 从PDF文档中按指定页码提取文字
def extract_text_from_pdf(filename, page_numbers, min_line_length):
    """
    从PDF文件中提取指定页码的文本内容
    完整处理流程：PDF文本 → full_text → 按行分割 → buffer合并 → paragraphs列表
    """
    # 声明三个存储变量
    full_text = ""      # 用于存储从PDF中提取的完整文本内容
    buffer = ""         # 临时缓冲区，用于合并短行形成完整段落
    paragraphs = []    # 存储最终处理完的所有段落，列表形式

    # 提取全部文本，并按一行一行进行截取，并在每一行后面加上换行符
    for i, page_layout in enumerate(extract_pages(filename)):
        # 如果指定了页码范围，则跳过不在范围内的页码
        if page_numbers is not None and i not in page_numbers:
            continue
        # 遍历页面布局中的所有元素，提取文本内容
        for element in page_layout:
            # 仅处理文本容器类型的元素
            if isinstance(element, LTTextContainer):
                # 遍历文本容器中的每一行文本
                for text_line in element:
                    # 将每一行文本添加到完整文本变量中，去除首尾空白字符并添加换行符
                    full_text += text_line.get_text().strip() + "\n"

    # 按行分割完整文本
    lines = full_text.splitlines()

    # 逐行处理文本，合并短行形成段落
    for line in lines:
        stripped_line = line.strip()
        if len(stripped_line) >= min_line_length:
            if buffer:
                paragraphs.append(buffer.strip())
                buffer = ""
            paragraphs.append(stripped_line)
        else:
            buffer += " " + stripped_line

    # 处理剩余的缓冲区内容
    if buffer:
        paragraphs.append(buffer.strip())

    return paragraphs


# 将处理过的段落按句子进行切割，使用重叠块的方式，保证上下文连续性
def split_paragraphs_into_chunks(paragraphs, chunk_size=800, overlap_size=200):
    """
    将段落列表按句子进行切割，使用重叠块的方式，保证上下文连续性
    参数:
        paragraphs (list): 段落列表
        chunk_size (int): 每个文本块的最大字符数
        overlap_size (int): 重叠部分的字符数
    返回:
        list: 切割后的文本块列表
    """
    sentences = [s.strip() for p in paragraphs for s in sent_tokenize(p)]
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = sentences[i]
        overlap = ""
        prev = i - 1
        # 回溯计算重叠部分
        while prev >= 0 and len(sentences[prev]) + len(overlap) <= overlap_size:
            overlap = sentences[prev] + " " + overlap
            prev -= 1
        chunk = overlap + chunk
        next = i + 1

        # 向后计算当前chunk
        while next < len(sentences) and len(sentences[next]) + len(chunk) <= chunk_size:
            chunk += " " + sentences[next]
            next += 1
        chunks.append(chunk.strip())
        i = next
    return chunks


# 获取文本数据
def get_paragraphs(filename, page_numbers, min_line_length):
    # 调用处理PDF文本的函数
    paragraphs = extract_text_from_pdf(filename, page_numbers, min_line_length)
    # 调用切割段落的函数
    chunks = split_paragraphs_into_chunks(paragraphs, 800, 200)
    # 返回切割后的文本块列表
    return chunks


# 主入口
if __name__ == "__main__":
    # 测试英文文档
    # 初始化参数
    filename = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input", "deepseek-v3-1-4.pdf")
    page_numbers = [0, 3]  # 处理所有页码
    min_line_length = 10  # 最小行长度

    # 调用获取段落函数
    paragraphs = get_paragraphs(filename, page_numbers, min_line_length)

    # 输出结果
    logger.info(f"展示3段截取的片段\n")
    logger.info(f"截取的片段1：{paragraphs[0]}\n")
    logger.info(f"截取的片段2：{paragraphs[1]}\n")
    logger.info(f"截取的片段3：{paragraphs[2]}\n")