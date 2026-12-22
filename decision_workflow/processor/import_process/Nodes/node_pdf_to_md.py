import json
import logging
import subprocess

from decision_workflow.processor.import_process.base import BaseNode, setup_logging
from decision_workflow.processor.import_process.exceptions import PdfConversionError
from decision_workflow.processor.import_process.state import ImportGraphState


class NodePdfToMd(BaseNode):
    name: str = "pdf_to_md"

    def process(self, state: ImportGraphState):

        pdf_path = state["pdf_path"]
        file_dir = state["file_dir"]
        state["md_path"] = file_dir + "\\" + state["file_title"] + ".md"
        processed_code = self._excute_mineru(pdf_path, file_dir)
        if processed_code != 0:
            raise PdfConversionError(message=f"MinerU执行失败，状态码：{processed_code}", node_name=self.name)
        else:
            self.logger.info(f"MinerU执行成功，PDF转MD完成")
        return state

    # 使用mineru进行pdf转md
    # minerU命令 mineru-kit parse "pdf_path" -o "md_path" --tier standard
    def _excute_mineru(self, pdf_path, file_dir):
        cmd = [
            "mineru-kit", "parse", pdf_path,
            "-o", file_dir,
            "--tier", "standard"
        ]

        # 2、启动子进程执行cmd命令
        process = subprocess.Popen(
            args=cmd,  # 命令，列表形式最安全
            stdout=subprocess.PIPE,  # 标准输出走管道，父进程可读
            # stderr=subprocess.PIPE,        # 【被注释】stderr 直接继承父进程 → 打印到你的控制台
            text=True,  # 文本模式（等价于 universal_newlines=True）
            encoding="utf-8",  # 显式指定编码
            errors="replace",  # 解码失败用替换，不抛异常
            bufsize=1,  # 行缓冲（仅在 text=True 时合法）
        )
        # 3、读取子进程的输出
        # for line in process.stdout:
        #     self.logger.info(f"MinerU 产生的日志：{line}")
        # 4、等待子进程完成，获取状态码
        processed_code = process.wait()

        return processed_code


if __name__ == "__main__":
    # 启动日志
    setup_logging()
    # 第一个节点，入口节点的输出作为本节点的输入
    state = {
        "task_id": "",
        "is_pdf_read_enabled": True,
        "is_md_read_enabled": False,
        "file_dir": "D:\\PythonProject\\ai_decision_agent\\docs",
        "import_file_path": "D:\\PythonProject\\ai_decision_agent\\docs\\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
        "pdf_path": "D:\\PythonProject\\ai_decision_agent\\docs\\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
        "md_path": "",
        "file_title": "H3C LA2608室内无线网关 用户手册-6W100-整本手册",
        "md_content": "",
        "chunks": [],
        "item_name": ""
    }
    # 创建节点对象，执行节点process()方法
    node = NodePdfToMd()
    result = node(state)
    logging.getLogger().info(json.dumps(result, indent=4, ensure_ascii=False))
