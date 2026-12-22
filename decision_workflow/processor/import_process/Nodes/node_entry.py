import json
import logging
from pathlib import Path

from decision_workflow.processor.import_process.base import BaseNode, setup_logging
from decision_workflow.processor.import_process.exceptions import ValidationError
from decision_workflow.processor.import_process.state import ImportGraphState, create_default_state


class NodeEntry(BaseNode):

    name: str = "NodeEntry"

    def process(self, state: ImportGraphState) :

        # 1.获取输入参数：import_file_path、file_dir
        self.log_step("step1","获取文档路径")
        import_file_path = state.get("import_file_path", "")
        file_dir = state.get("file_dir", "")

        # 2. 校验导入的文件是否存在：import_file_path
        self.log_step("step2","校验文件是否存在")
        if not import_file_path or not file_dir:
            raise ValidationError(message="文件或目录不存在",node_name=self.name)

        # 3.判断文件类型是否为PDF 或Markdown。  pathlib
        # 如果文件后缀是pdf，则设置is_pdf_read_enabled为True，并设置pdf_path；如果文件后缀是md，则设置is_md_read_enabled为True，并设置md_path。
        self.log_step("step3","判断文件类型")
        path = Path(import_file_path)
        if path.suffix.lower() == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif path.suffix.lower() == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(message="文件类型不支持",node_name=self.name)

        # 5. 提取文件名称，设置到file_title中
        state["file_title"] = path.stem

        # 6.返回更新后的流程状态。
        return state

if __name__ == "__main__":
    setup_logging()  # 开启日志记录

    # 初始化节点默认值，设置导入文件路径和目录
    state1 = create_default_state(
        import_file_path=r"D:\PythonProject\ai_decision_agent\docs\hak180产品安全手册.pdf",
        file_dir=r"D:\PythonProject\ai_decision_agent\docs",
    )
    # 创建节点实例
    node_entry = NodeEntry()

    result= node_entry(state1)

    logging.getLogger().info(
        json.dumps(result, indent=4, ensure_ascii=False)
    )

