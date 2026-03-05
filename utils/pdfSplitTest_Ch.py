"""
步骤4

中文PDF解析、切块

举例如下：初始设置

  - sentences[10]，每个句子50字符
  - chunk_size=200
  - overlap_size=100

  执行过程分解

  第一步：句子初始化（第66行）

  sentences = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]

  第二步：进入主循环（第69行）

  i = 0  # 从第一个句子开始
  chunks = []

  ---
  第一轮处理（i=0，当前句子S1）

  初始化变量（第70-73行）：

  chunk = sentences[i]      # chunk = "S1"
  overlap = ''              # overlap = ""
  prev_len = 0              # 未使用的变量
  prev = i - 1 = -1         # prev = -1

  计算重叠部分（第75-77行）：

  while prev >= 0 and len(sentences[prev])+len(overlap) <= overlap_size:
  - 条件检查：prev >= 0 → -1 >= 0 为 False
  - 循环不执行，overlap = ""

  构建当前块（第78行）：

  chunk = overlap + chunk   # chunk = "" + "S1" = "S1"

  向后扩展（第81-83行）：

  next = i + 1 = 1
  while next < len(sentences) and len(sentences[next])+len(chunk) <= chunk_size:

  迭代1：
  - len("S2") + len("S1") = 50 + 50 = 100 <= 200 ✓
  - chunk = "S1" + " S2" = "S1 S2"
  - next = 2

  迭代2：
  - len("S3") + len("S1 S2") = 50 + 100 = 150 <= 200 ✓
  - chunk = "S1 S2" + " S3" = "S1 S2 S3"
  - next = 3

  迭代3：
  - len("S4") + len("S1 S2 S3") = 50 + 150 = 200 <= 200 ✓
  - chunk = "S1 S2 S3" + " S4" = "S1 S2 S3 S4"
  - next = 4

  迭代4：
  - len("S5") + len("S1 S2 S3 S4") = 50 + 200 = 250 > 200 ✗
  - 循环停止

  保存块并移动索引（第84-85行）：

  chunks.append(chunk)      # chunks = ["S1 S2 S3 S4"]
  i = next = 4              # i = 4

  ---
  第二轮处理（i=4，当前句子S5）

  初始化变量（第70-73行）：

  chunk = sentences[i]      # chunk = "S5"
  overlap = ''              # overlap = ""
  prev_len = 0
  prev = i - 1 = 3          # prev = 3（指向S4）

  计算重叠部分（第75-77行）：

  while prev >= 0 and len(sentences[prev])+len(overlap) <= overlap_size:

  迭代1：
  - prev >= 0 → 3 >= 0 ✓
  - len("S4") + len("") = 50 + 0 = 50 <= 100 ✓
  - overlap = "S4 " + "" = "S4 "
  - prev = 2

  迭代2：
  - prev >= 0 → 2 >= 0 ✓
  - len("S3") + len("S4 ") = 50 + 50 = 100 <= 100 ✓
  - overlap = "S3 " + "S4 " = "S3 S4 "
  - prev = 1

  迭代3：
  - prev >= 0 → 1 >= 0 ✓
  - len("S2") + len("S3 S4 ") = 50 + 100 = 150 > 100 ✗
  - 循环停止

  结果：overlap = "S3 S4 "

  构建当前块（第78行）：

  chunk = overlap + chunk   # chunk = "S3 S4 " + "S5" = "S3 S4 S5"

  向后扩展（第81-83行）：

  next = i + 1 = 5
  while next < len(sentences) and len(sentences[next])+len(chunk) <= chunk_size:

  迭代1：
  - len("S6") + len("S3 S4 S5") = 50 + 150 = 200 <= 200 ✓
  - chunk = "S3 S4 S5" + " S6" = "S3 S4 S5 S6"
  - next = 6

  迭代2：
  - len("S7") + len("S3 S4 S5 S6") = 50 + 200 = 250 > 200 ✗
  - 循环停止

  保存块并移动索引（第84-85行）：

  chunks.append(chunk)      # chunks = ["S1 S2 S3 S4", "S3 S4 S5 S6"]
  i = next = 6              # i = 6

  ---
  第三轮处理（i=6，当前句子S7）

  按照相同逻辑：
  - 重叠部分：从S6回溯 → "S5 S6 "
  - 当前块：加上S7 → "S5 S6 S7"
  - 向后扩展：加上S8 → "S5 S6 S7 S8"
  - 结果：chunks = ["S1 S2 S3 S4", "S3 S4 S5 S6", "S5 S6 S7 S8"]

  最终结果

  chunks = [
      "S1 S2 S3 S4",    # 无重叠
      "S3 S4 S5 S6",    # 重叠" S3 S4"
      "S5 S6 S7 S8",    # 重叠" S5 S6"
      "S7 S8 S9 S10"    # 重叠" S7 S8"
  ]

  这就是完整的执行过程！每个块都包含前一个块的部分内容，确保上下文连续性。

"""

import logging # 日志模块
import re # 正则表达式模块
import os # 路径模块
from pdfminer.high_level import extract_pages # PDF页面提取模块
from pdfminer.layout import LTTextContainer # PDF文本容器模块

# 设置日志模板
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# 当处理中文PDF文本时，按照标点进行断句
def sentence_tokenize(input_text: str) -> list:
    """
    根据中文标点符号对输入文本进行断句
    参数:
        input_text (str): 输入的中文文本
    返回:
        list: 断句后的文本列表
    """
    # 定义中文标点符号的正则表达式模式
    pattern = r'(?<=[。！？；?!])'
    # 使用正则表达式进行断句
    sentences = re.split(pattern, input_text)
    # 去除空字符串并返回结果
    return [sentence.strip() for sentence in sentences if sentence.strip()]


# PDF文档处理函数，从PDF文件中按指定页码提取文字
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
    lines = full_text.split("\n")
    """
    合并段落：将lines循环，取出每一个片段 text 进行合并
    - 首先判断 text 的最小行的长度是否大于 min_line_length 设置的值
    - 如果大于 min_line_length，则将该 text 拼接在 buffer 后面，如果该 text 不是以连字符“-”结尾，则在前行加上一个空格，
      如果该 text 是以连字符“-”结尾，则去掉连字符
    
    - 如果小于 min_line_length 且 buffer中有内容，则将 text 添加到 paragraphs 列表中
    - 最后，处理剩余的缓冲区内容，在遍历结束后，如果 buffer 中还有内容，则将其添加到 paragraphs 列表中 
    """
    # 循环处理每一行文本
    for text in lines:
        # 判断当前行文本的长度是否大于等于最小行长度
        if len(text) >= min_line_length:
            # 将当前行文本添加到缓冲区
            buffer += (" " + text) if not text.endswith("-") else text.split("-")
        # 如果当前行文本长度小于最小行长度
        elif buffer:
            # 将缓冲区内容添加到段落列表中
            paragraphs.append(buffer.strip())
            # 清空缓冲区
            buffer = ""
    # 处理剩余的缓冲区内容
    if buffer:
        # 将缓冲区内容添加到段落列表中
        paragraphs.append(buffer.strip())
    # 返回处理后的段落列表
    return paragraphs


# 将处理后的PDF文档按一定粒度进行切割
def split_paragraphs(paragraphs, chunk_size=800, overlap_size=200):
    """
    将段落列表按指定的最大块大小和重叠大小进行切割，重叠部分用于保持上下文连续性
    参数:
        paragraphs (list): 段落列表
        chunk_size=800 (int): 最大块大小
        overlap_size=200 (int): 重叠大小
    返回:
        list: 切割后的文本块列表
    """
    # 句子预处理，将段落按中文标点拆分成句子，去除每个句子前后的空白符，最后得到一个扁平化的句子列表
    sentences = [s.strip() for p in paragraphs for s in sentence_tokenize(p)]
    # 存储文档块的列表
    chunks = []
    # 表示当前被处理的句子索引
    i = 0
    # 主循环处理句子列表，直到处理完所有句子
    while i < len(sentences):
        # 当前处理的句子
        chunk = sentences[i]
        # 与前一个块的重叠部分
        overlap = ""
        # 前一个重叠部分的长度
        prev_len = 0
        # 指向前一个句子的索引
        prev = i - 1

        # 向前查找重叠部分，从当前句子向前回溯，不断添加前面的句子，直到达到重叠大小限制
        while prev >= 0 and len(sentences[prev]) + len(overlap) <= overlap_size:
            # 将前一个句子添加到重叠部分
            overlap = sentences[prev] + " " + overlap
            # 记录前一个句子的长度
            prev_len += 1
            # 移动到更前一个句子
            prev -= 1
        # 将重叠部分与当前句子合并
        chunk = overlap + " " + chunk

        # 继续添加句子直到达到块大小限制
        next = i + 1

        # 向后添加句子，直到达到块大小限制 
        while next < len(sentences) and len(chunk) + len(sentences[next]) <= chunk_size:
            chunk += " " + sentences[next]
            next += 1
        # 保存块并移动句子索引
        chunks.append(chunk)
        i = next
    # 返回切割后的文本块列表
    return chunks


# 获取文本数据
def get_paragraphs(filename, page_numbers, min_line_length):
    # 从PDF文件中提取文本并进行切割
    paragraphs = extract_text_from_pdf(filename, page_numbers, min_line_length)
    # 将段落切割成更小的文本块
    chunks = split_paragraphs(paragraphs, 800, 200)
    # 返回切割后的文本块
    return chunks


if __name__ == "__main__":
    # 测试PDF拆分功能
    paragraphs = get_paragraphs(
        filename=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input", "健康档案.pdf"),
        page_numbers=[0, 1],  # 仅处理第一页和第二页
        min_line_length=10    # 最小行长度设置为10
    )

    # 测试前3条段落
    logger.info(f"只展示3段截取的片段")
    logger.info(f"截取的片段1: {paragraphs[0]}\n")
    logger.info(f"截取的片段2: {paragraphs[1]}\n")
    logger.info(f"截取的片段3: {paragraphs[2]}\n")

