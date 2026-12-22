import json
import logging
import re
from pathlib import Path
from typing import Tuple, List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from decision_workflow.processor.import_process.base import BaseNode, setup_logging
from decision_workflow.processor.import_process.exceptions import StateFieldError
from decision_workflow.processor.import_process.state import ImportGraphState


class NodeDocumentSplit(BaseNode):
    """文档分割节点"""

    # 节点名称
    name = "node_doc_split"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 步骤1：参数校验，加载并标准化输入数据
        # 输出：标准化后的md_content、文件标题
        content, file_title = self._step1_validate_status(state)

        # 步骤2：按MD标题进行初次切分
        # 输出：初切后的章节列表、识别到的有效标题数量、MD原始文本总行数（为后续统计/日志使用）
        sections, title_count, lines_count = self._step_2_split_by_titles(content, file_title)

        # 步骤3：无标题章节处理
        # 输出：有标题则返回步骤2的章节列表；无标题则将全文封装为单个「无标题」章节，保证数据格式统一
        sections = self._step_3_handle_no_title(content, sections, title_count, file_title)

        # 步骤4：Chunk精细化处理（核心：长切短合，适配大模型 / 检索）
        # 1.切分超长章节  2.合并过短章节  3.父标题兜底（适配Milvus向量库schema）
        sections = self._step_4_chunk_refine_chunks(sections)

        # 步骤5：输出文档切分统计信息
        # 作用：打印核心统计数据，便于监控切分效果、调试问题（原始行数/最终Chunk数/首个Chunk预览）
        self._step_5_print_stats(lines_count, sections)

        # 步骤6：Chunk结果本地JSON备份 + 状态更新
        # 作用：将最终Chunk列表备份到docs目录的chunks.json，便于后续问题排查、数据复用
        self._step_6_backup(state, sections)

        # 文档切分处理完毕，更新chunks
        state["chunks"] = sections

        return state



    def _step1_validate_status(self, state: ImportGraphState) -> Tuple[str, str]:
        md_content = state.get("md_content", "")
        file_title = state.get("file_title", "")
        if not md_content:
            raise StateFieldError(message="文件内容为空")
        if not file_title:
            raise StateFieldError(message="文件标题为空")

        # 统一换行符。基础标准化：统一 Markdown 文本中的换行符，将 \r\n 和 \r 全部转换为 \n，消除不同操作系统的换行符差异。
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
        # 新增：清洗 BOM 和零宽字符，避免标题正则匹配失败
        for ch in ("\ufeff", "\u200b", "\u200c", "\u200d"):
            md_content = md_content.replace(ch, "")
        return md_content, file_title

    def _step_2_split_by_titles(self, content: str, file_title: str) -> Tuple[List[str], int, int]:
        title_pattern = r'\s*#{1,6}\s+.+'  # MD标题正则表达式
        # 2、初始化数据
        lines = content.split("\n")
        sections = []  # 章节列表
        title_count = 0  # 标题数量
        current_title = ""  # 当前章节的标题
        current_lines = []  # 当前标题和下一个标题之间的文本内容
        in_code_block = False

        # 3、定义内部函数组装sections列表
        def _flush_section():
            """内部辅助函数：将当前缓存的章节写入sections，空缓存则跳过"""
            if not current_lines:
                return
            sections.append({
                "title": current_title,
                # 每段内容使用 \n换行区分
                "content": "\n".join(current_lines),
                "file_title": file_title,
            })

        # 4、遍历每一行： 通过正则识别标题、代码块
        for line in lines:
            # 去除每一行的空格
            stripped_line = line.strip()
            # 如果当前行是空字符串，就跳过。
            # if not stripped_line:
            #     continue

            # 判断是否在代码块中： ``` 或 ~~~  这种不要识别为标题
            if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                in_code_block = not in_code_block
                current_lines.append(line)
                continue

            # 如果当前行是标题，则将当前缓存的章节写入sections，并重置当前章节的标题和内容
            if not in_code_block and re.match(title_pattern, stripped_line):
                _flush_section()
                current_title = stripped_line
                current_lines = [current_title]
                title_count += 1
                continue

            # 不是标题，则将当前行添加到当前章节的内容中
            else:
                current_lines.append(line)

            # 最后一个标题写入sections中
        _flush_section()
        self.logger.info(f"文档粗切分完成, 共{title_count}个标题, 切分后共{len(sections)}个章节")
        return sections, title_count, len(lines)

    def _step_3_handle_no_title(self, content: str, sections: List, title_count: int, file_title: str):
        if title_count == 0:
            self.logger.warning(f"步骤3：未识别到任何MD标题，将全文作为单个章节处理，文件：{file_title}")
            return [{"title": "无标题", "content": content, "file_title": file_title}]
        else:
            return sections

    def _step_4_chunk_refine_chunks(self, sections):
        # 1.切分超长章节 ，所有章节控制在 config.max_content_length 以内
        refined_split = []
        for sec in sections:
            refined_split.extend(self._split_long_section(sec))
        self.logger.info(f"步骤4-1：超长章节切分完成，共生成{len(refined_split)}个初始子Chunk")

        # 2.合并过短章节 , 所有章节控制在 config.min_content_length 以内
        final_sections = self._merge_short_sections(refined_split)
        self.logger.info(f"步骤4-2：过短章节合并完成，最终得到{len(final_sections)}个Chunk")

        # 3：父标题兜底 → 适配Milvus向量库schema（parent_title为必填字段）
        # 兜底规则：无parent_title则用自身title，title也无则填空字符串
        for sec in final_sections:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title") or ""
        self.logger.debug(f"步骤4-3：父标题兜底完成，所有Chunk均包含parent_title字段")

        return final_sections

    def _split_long_section(self, sec):
        content = sec.get("content", "")
        # 如果当前章节内容长度小于等于配置的最大内容长度，则返回当前章节
        if len(content) <= self.config.max_content_length:
            return [sec]

        # 如果当前章节内容长度大于配置的最大内容长度，则进行切分

        title = sec.get("title", "")
        # 获取章节标题，给标题添加空行， 用于分割正文
        prefix = f"{title}\n\n" if title else ""

        # 计算正文可用长度：总长度 - 标题前缀长度。 可用长度小于等于0，直接返回section
        available_length = self.config.max_content_length - len(prefix)
        if available_length <= 0:
            return [sec]

        # content内容中，如含有标题，截断去掉标题，避免重复
        body = content
        if title and body.lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()

        # 5、初始化LangChain递归分割器RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_length,  # 正文部分最大长度（已扣除标题）
            chunk_overlap=0,  # 无重叠：按标题切分后语义完整，无需重叠
            # 分割符优先级：空行(段落)→换行→中文标点→英文标点→空格，最后硬拆（在 chunk_size 位置强制切断）
            # 先用第一个分隔符进行切分，切分后如果某个 Chunk 还是超过 chunk_size，则继续用下一个优先级的分隔符切分
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )
        # 保存长章节节分后的所有子章节列表
        sub_sections = []

        # 6、通过递归分割器切分段落，遍历
        for idx, chunk in enumerate(splitter.split_text(body), start=1):

            # 清理空内容：跳过切分后的空字符串
            text = chunk.strip()
            if not text:
                continue

            # 组装子Chunk完整内容 = 标题前缀 + 切分后的正文
            full_text = (prefix + text).strip()

            # 子章节元信息：保留父级关联，添加序号，便于后续检索/溯源
            sub_sections.append({
                "title": f"{title}-{idx}" if title else f"chunk-{idx}",  # 子Chunk标题（带序号）
                "content": full_text,  # 切分后的完整内容
                "parent_title": title,  # 父章节标题（用于后续合并）
                "part": idx,  # 子Chunk序号
                "file_title": sec.get("file_title"),  # 所属文件标题
            })
        self.logger.debug(f"超长章节切分完成：{title} → 生成{len(sub_sections)}个子Chunk")
        return sub_sections

    def _merge_short_sections(self, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """合并过短章节 → 减少碎片化，提升后续检索/大模型调用效果"""
        # 1、参数校验：空列表直接返回
        if not sections:
            return []

        merged_sections = []  # 最终合并结果
        current_chunk = None  # 迭代累加器：保存当前待合并的Chunk

        # 2、遍历切分结果sections
        for sec in sections:

            # 2.1、第一个Chunk直接作为当前待合并块
            if current_chunk is None:
                current_chunk = sec
                continue

            # 2.2、合并条件1：当前块长度 < min_content_length（默认 500）
            is_current_short = len(current_chunk["content"]) < self.config.min_content_length

            # 2.3、合并条件2：前后两个块 parent_title 相同，且不为空
            cur_parent = current_chunk.get("parent_title") or ""
            next_parent = sec.get("parent_title") or ""
            is_same_parent = (cur_parent == next_parent) and (cur_parent != "")

            # 2.4、两个条件都满足才合并；否则把当前块写入结果，切换为新的待合并块
            if is_current_short and is_same_parent:
                # 去掉下一块开头重复的父标题，避免内容冗余
                next_content = sec.get("content", "")
                if next_parent and next_content.startswith(next_parent):
                    next_content = next_content[len(next_parent):].lstrip()

                # 空行分隔合并
                current_chunk["content"] += "\n\n" + next_content

                # 更新子Chunk序号
                if "part" in sec:
                    current_chunk["part"] = sec["part"]

                self.logger.info(
                    f"合并短Chunk：{current_chunk.get('parent_title')} → 累计长度{len(current_chunk['content'])}"
                )
            else:
                merged_sections.append(current_chunk)
                current_chunk = sec

        # 2.5、循环结束后，将最后一个待合并块加入结果
        if current_chunk is not None:
            merged_sections.append(current_chunk)

        return merged_sections

    def _step_5_print_stats(self, lines_count: int, sections: List[Dict[str, str]]):
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{len(sections)}")

    def _step_6_backup(self, state: ImportGraphState, sections: List[Dict[str, str]]):
        self.logger.info("-" * 50 + " Chunk结果本地JSON备份 " + "-" * 50)

        save_path = Path(state["md_path"]).resolve().parent / 'chunks' / f"{state['file_title']}chunks.json"

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=4)
        except Exception as e:
            self.logger.error(f"Chunk结果本地JSON备份失败：{e}")


if __name__ == "__main__":
    # 开启日志配置
    setup_logging()
    md_content = Path(
        r"D:\PythonProject\ai_decision_agent\docs\md_new\hak180产品安全手册.md").read_text(
        encoding="utf-8")
    state = {"md_content": md_content, "file_title": "hak180产品安全手册", "md_path": r"D:\PythonProject\ai_decision_agent\docs\hak180产品安全手册.md"}
    node = NodeDocumentSplit()
    result = node(state)
    logging.getLogger().info(json.dumps(result, indent=4, ensure_ascii=False))
