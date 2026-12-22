import base64
import hashlib
import io
import re
import time
from pathlib import Path

from minio import Minio

from decision_workflow.processor.import_process.config import get_config

# 匹配 markdown 中的 base64 图片: ![](data:image/png;base64,xxx)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(data:(image/[\w.+-]+);base64,([A-Za-z0-9+/=\s]+)\)")

# mime 类型到文件扩展名的映射(未列出的取 mime 子类型, 如 image/tiff -> .tiff)
_MIME_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}


class MDImageUtil:
    minio_client = None

    @staticmethod
    def extract_images(md_content: str) -> list[dict]:
        """
        提取 Markdown 文档中所有「base64 内嵌图片」，解码为二进制并打包成字典返回。

        匹配目标（由模块级正则 _IMAGE_RE 负责）：
            ![alt](data:image/jpeg;base64,/9j/4AAQSkZJRg...)

        参数:
            md_content: 完整的 Markdown 文本内容（已按 utf-8 读入的 str）

        返回:
            list[dict]，每个 dict 表示一张图片，字段含义如下：
                start    : int    图片标签在原文中的起始字符下标（含），用于回填替换
                end      : int    图片标签在原文中的结束字符下标（不含），用于回填替换
                mime     : str    MIME 类型，例如 "image/jpeg"
                ext      : str    建议的文件扩展名，例如 ".jpg"
                data     : bytes  解码后的图片二进制（可直接写入磁盘）
                data_uri : str    完整的 data URI，可直接塞给 LLM 多模态接口
           若文档中没有任何 base64 图片，返回空列表 []。
        """
        # 用于收集所有图片信息，最终一次性返回
        images = []

        # 用 finditer 而非 findall：finditer 返回 Match 对象，
        # 能拿到 group / start / end 等元信息；findall 只返回字符串，无法得到位置。
        for m in _IMAGE_RE.finditer(md_content):
            # ------------------------------------------------------------------
            # ① 取 MIME 类型（正则第 1 个捕获组）
            #    例："image/jpeg"、"image/png"
            # ------------------------------------------------------------------
            mime = m.group(1)

            # ------------------------------------------------------------------
            # ② 取 base64 内容（正则第 2 个捕获组），并清除所有空白字符
            #    原因：base64 标准不允许空白，但实际 md 文件里经常出现换行/空格
            #          （如每 76 字符一行），不去掉会导致 b64decode 报错。
            #    例："iVBORw0KGgo=\nAAAAB" -> "iVBORw0KGgo=AAAAB"
            # ------------------------------------------------------------------
            raw_base64 = re.sub(r"\s+", "", m.group(2))

            # ------------------------------------------------------------------
            # ③ 把 base64 文本解码为二进制字节
            #    例："/9j/4AAQ..." -> b'\xff\xd8\xff\xe0...'（JPEG 文件头 FF D8 FF）
            #    解码可能失败（长度不合法、含非法字符等），因此需要 try 包裹
            # ------------------------------------------------------------------
            try:
                data = base64.b64decode(raw_base64)
            except Exception:
                # ④ 容错：单张图片损坏不应导致整个流程失败，
                #    直接跳过这张，继续处理下一张图片
                continue

            # ------------------------------------------------------------------
            # ⑤ 打包一张图片的全部信息
            # ------------------------------------------------------------------
            images.append({
                # 标签在原文中的起止下标，用于后续「把 base64 替换成相对路径」：
                #   new_md = md[:start] + "![](images/img_1.jpg)" + md[end:]
                "start": m.start(),
                "end": m.end(),

                # MIME 类型，如 "image/jpeg"
                "mime": mime,

                # 扩展名：优先查表 _MIME_EXT；
                # 查不到时退化为「取 mime 斜杠后的子类型」，
                #   例：image/tiff -> ".tiff"
                # 这样未知类型也能存盘，不会因 KeyError 崩掉。
                "ext": _MIME_EXT.get(mime, "." + mime.split("/")[-1]),

                # 解码后的二进制数据，可直接 f.write(data) 落盘
                "data": data,

                # 重新拼好的 data URI（用清洗后的 base64，不含空白），
                # 便于直接把图片交给 LLM（如 OpenAI 多模态、Qwen-VL 等）
                "data_uri": f"data:{mime};base64,{raw_base64}",
            })

        # 返回所有成功提取的图片信息
        return images

    @staticmethod
    def get_context(md_content: str, start: int, end: int, char_count: int = 50) -> tuple[str, str]:
        """截取图片标签前后的上下文文本, 各 char_count 个字符"""
        before = md_content[max(0, start - char_count):start]  #max (0, start - char_count) 确保不会越界
        after = md_content[end:end + char_count]
        return before, after

    # ==================== 摘要生成 ====================
    @staticmethod
    def generate_summary(image: dict, before: str, after: str) -> str:
        """
        调用 qwen3-vl-flash 生成图片摘要

        将图片与前后文上下文一起发给视觉模型, 返回一句话中文描述
        """
        from openai import OpenAI

        conf = get_config()

        client = OpenAI(
            api_key=conf.openai_api_key,
            base_url=conf.openai_api_base,
        )
        prompt = (
            "请根据上下文和图片内容，用一句话描述这张图片的内容, 不超过30字, 直接输出描述本身。\n"
            f"图片所在文档的上下文(仅供参考):\n前文: {before}\n后文: {after}"
        )
        resp = client.chat.completions.create(
            model=conf.vl_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image["data_uri"]}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        # 简单限流: 按每分钟请求数控制调用频率
        time.sleep(60 / conf.requests_per_minute)
        return resp.choices[0].message.content.strip()

    # ==================== 保存 ====================
    @staticmethod
    def save_to_docs(md_path: Path, content: str) -> Path:
        """保存处理后的文档, 默认到项目根目录下的 docs/md_new 目录(文件名不变)"""
        docs_dir = Path(__file__).resolve().parents[1] / "docs" / "md_new"

        # docs_dir.mkdir(parents=True, exist_ok=True)
        output_path = docs_dir / md_path.name
        output_path.write_text(content, encoding="utf-8")
        return output_path

    # ==================== MinIO 上传 ====================
    @staticmethod
    def upload_to_minio(image: dict) -> str:
        """
        上传图片到 MinIO, 返回可访问的图片链接

        对象名 = 图片内容 md5 + 扩展名, 相同图片自动去重
        """
        conf = get_config()

        client = MDImageUtil.get_minio_client()
        bucket = conf.minio_bucket
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        object_name = hashlib.md5(image["data"]).hexdigest() + image["ext"]
        client.put_object(
            bucket,
            object_name,
            io.BytesIO(image["data"]),
            length=len(image["data"]),
            content_type=image["mime"],
        )
        return f"{conf.get_minio_base_url()}/{bucket}/{object_name}"

    @staticmethod
    def get_minio_client():
        """懒加载 MinIO 客户端"""
        config = get_config()
        if MDImageUtil.minio_client is None:
            MDImageUtil.minio_client = Minio(
                config.minio_endpoint,
                access_key=config.minio_access_key,
                secret_key=config.minio_secret_key,
                secure=config.minio_secure,
            )
        return MDImageUtil.minio_client



