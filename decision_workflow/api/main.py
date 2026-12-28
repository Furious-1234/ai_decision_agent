"""FastAPI 入口。"""

import logging
import sys
from pathlib import Path

# 现有工作流同时使用 package import 和顶层 processor/prompts import。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSOR_ROOT = PROJECT_ROOT / "decision_workflow" / "processor"
WORKFLOW_ROOT = PROJECT_ROOT / "decision_workflow"
for import_path in (PROJECT_ROOT, PROCESSOR_ROOT, WORKFLOW_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from decision_workflow.api.routers.chat import router as chat_router
from decision_workflow.api.routers.imports import router as imports_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="企业产品问答 API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)
app.include_router(imports_router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": "请求参数无效，请检查问题内容和文件参数。"})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("API 请求失败 path=%s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "服务暂时不可用，请稍后重试。"})
