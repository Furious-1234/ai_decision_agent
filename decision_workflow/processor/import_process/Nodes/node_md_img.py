import json
import logging
from pathlib import Path

from processor.import_process.base import BaseNode, setup_logging
from processor.import_process.exceptions import ValidationError
from processor.import_process.state import ImportGraphState, create_default_state
from utils.md_image_util import MDImageUtil


class NodeMdImg(BaseNode):
    name = "node_md_img"

    def process(self, state: ImportGraphState):
        """
        处理 markdown 图片:
        1、读取md； 2、md图片上传minio； 3、调用大模型生成图片摘要；替换图片 4、保存处理后的md文档到 docs 目录
        Args:
            state: 节点共享数据状态，主要包含要处理的md路径

        Returns:
            返回处理后的md文档内容，更新到state中md_content字段。
        """

        md_path = Path(state.get("md_path", ""))  # 转为Path对象
        # 检查md文件是否存在
        if not md_path.exists():
            raise ValidationError(f"md文件不存在: {md_path}", node_name=self.name)
        # 读取md文件内容
        md_content = md_path.read_text(encoding="utf-8")

        # 处理md文件中的图片
        images = MDImageUtil.extract_images(md_content)  # 提取md文件中的图片
        self.log_step("step2", f"共找到 {len(images)} 张图片")

        new_content = md_content  # 创建一个新的md内容，用于替换图片

        # 从后向前替换，避免前面的替换改变后续图片的下标。
        for image in reversed(images):
            # 上传图片到minio, 失败不会影响后续图片上传
            try:
                url = MDImageUtil.upload_to_minio(image)
            except Exception as e:
                self.log_step("step3", f"图片上传失败: {e}")
                continue

            # 截取图片前后50个字符的内容
            start = image["start"]
            end = image["end"]
            before, after = MDImageUtil.get_context(md_content, start, end)

            # 生成图片摘要
            summaries = MDImageUtil.generate_summary(image, before, after)

            # 替换为 ![摘要](minio链接) , 例如：md[:start] + "![](images/img_1.jpg)" + md[end:]
            new_content = new_content[:start] + f"![{summaries}]({url})" + new_content[end:]

        # 保存处理后的md文档到 docs/md_new 目录
        MDImageUtil.save_to_docs(md_path, new_content)

        # 更新state中的md_content字段
        state["md_content"] = new_content

        return state


if __name__ == "__main__":
    setup_logging()

    state = create_default_state(
        md_path=r"D:\PythonProject\ai_decision_agent\docs\H3C LA2608室内无线网关 用户手册-6W100-整本手册.md"
    )

    node = NodeMdImg()
    result = node(state)
    logging.getLogger().info(json.dumps(result, indent=4, ensure_ascii=False))
