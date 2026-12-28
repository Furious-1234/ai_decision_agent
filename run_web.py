"""同时启动 FastAPI 与 Vite 开发服务器。可直接运行此文件。"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def stop_process(process: subprocess.Popen) -> None:
    """结束由本启动脚本创建的进程及其子进程。"""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> int:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        print("未找到 npm。请先安装 Node.js 和 npm。", file=sys.stderr)
        return 1
    if not (WEB_DIR / "node_modules").exists():
        print("首次启动：正在安装前端依赖……")
        install = subprocess.run([npm, "install"], cwd=WEB_DIR, check=False)
        if install.returncode != 0:
            return install.returncode

    python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    backend = subprocess.Popen(
        [
            python,
            "-m",
            "uvicorn",
            "decision_workflow.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=PROJECT_ROOT,
    )

    if os.name == "nt":
        frontend_command = [
            "cmd.exe",
            "/d",
            "/s",
            "/c",
            "npm run dev -- --host 127.0.0.1",
        ]
    else:
        frontend_command = [npm, "run", "dev", "--", "--host", "127.0.0.1"]
    frontend = None
    try:
        # 给 API 一点启动时间，让 Vite 的 /api 代理马上可用。
        time.sleep(1)
        if backend.poll() is not None:
            print("FastAPI 启动失败，请检查端口 8000 和 Python 依赖。", file=sys.stderr)
            return backend.returncode or 1
        frontend = subprocess.Popen(frontend_command, cwd=WEB_DIR)
        print("\n服务已启动：")
        print("问答页面：http://127.0.0.1:5173")
        print("健康检查：http://127.0.0.1:8000/api/health")
        print("按 Ctrl+C 停止两个服务。\n")

        while backend.poll() is None and frontend.poll() is None:
            time.sleep(0.5)
        return backend.returncode or frontend.returncode or 0
    except KeyboardInterrupt:
        print("\n正在停止服务……")
        return 0
    finally:
        if frontend is not None:
            stop_process(frontend)
        stop_process(backend)


if __name__ == "__main__":
    raise SystemExit(main())
