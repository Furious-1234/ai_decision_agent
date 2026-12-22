"""上传 Markdown 内嵌的 Base64 图片，并用图片摘要和 MinIO 链接替换。"""

import base64
import hashlib
import io
import re
import sys
from pathlib import Path

# 允许直接运行此文件，也允许以 Python 模块方式运行。
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minio import Minio
from openai import OpenAI

from decision_workflow.processor.import_process.base import BaseNode, setup_logging
from decision_workflow.processor.import_process.config import get_config
from decision_workflow.processor.import_process.state import ImportGraphState

# 捕获图片标签的 alt、MIME 类型和 Base64 内容。允许内容中有空白和换行。
IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(data:(image/[\w.+-]+);base64,([A-Za-z0-9+/=\s]+)\)"
)
IMAGE_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}


class NodeMdImg1(BaseNode):
    name = "md_img"

    def process(self, state: ImportGraphState):
        md_path = Path(state["md_path"])
        content = md_path.read_text(encoding="utf-8")  # read_text 表示读取文件内容为字符串
        matches = list(IMAGE_RE.finditer(content))  # finditer 返回一个迭代器，包含所有匹配的图片标签

        if matches:
            config = self.config
            minio = Minio(
                config.minio_endpoint,
                access_key=config.minio_access_key,
                secret_key=config.minio_secret_key,
                secure=config.minio_secure,
            )
            if not minio.bucket_exists(config.minio_bucket):
                minio.make_bucket(config.minio_bucket)

            llm = OpenAI(api_key=config.openai_api_key, base_url=config.openai_api_base)
            replacements = []
            for match in matches:
                mime = match.group(2)
                image_data = base64.b64decode(re.sub(r"\s+", "", match.group(3)))
                ext = IMAGE_EXTENSIONS.get(mime, "." + mime.split("/")[-1])
                object_name = hashlib.md5(image_data).hexdigest() + ext
                minio.put_object(
                    config.minio_bucket,
                    object_name,
                    io.BytesIO(image_data),
                    length=len(image_data),
                    content_type=mime,
                )
                image_url = (
                    f"{config.get_minio_base_url()}/{config.minio_bucket}/{object_name}"
                )

                before = content[max(0, match.start() - 50):match.start()]
                after = content[match.end():match.end() + 50]
                prompt = (
                    "请结合图片及其文档上下文，用一句不超过30字的中文概括图片内容，"
                    "只输出摘要。\n"
                    f"图片前文：{before}\n图片后文：{after}"
                )
                response = llm.chat.completions.create(
                    model=config.vl_model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:" + mime + ";base64," +
                                           re.sub(r"\s+", "", match.group(3))
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }],
                )
                summary = response.choices[0].message.content.strip()
                replacements.append((match.start(), match.end(), f"![{summary}]({image_url})"))

            # 从后向前替换，避免前面的替换改变后续图片的下标。
            for start, end, replacement in reversed(replacements):
                content = content[:start] + replacement + content[end:]

        output_dir = PROJECT_ROOT / "docs" / "md_new"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / md_path.name
        output_path.write_text(content, encoding="utf-8")

        state["md_content"] = content
        self.logger.info("处理后的 Markdown 已保存：%s", output_path)
        return state


if __name__ == "__main__":
    import json
    import logging

    setup_logging()
    state = {
        "md_path": r"D:\PythonProject\ai_decision_agent\docs\hak180产品安全手册.md",
        "md_content": "",
    }
    result = NodeMdImg1()(state)
    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=2))
