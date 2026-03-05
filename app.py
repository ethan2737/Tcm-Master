"""
中医智能问答助手 - 统一启动入口文件

使用方法:
    uv run app.py

说明:
    此脚本会同时启动：
    - FastAPI 后端服务：http://localhost:8012
    - Gradio 前端界面：http://localhost:7860
"""

import os
import sys
import subprocess
import time
import signal
import threading

# 配置
BACKEND_PORT = 8012
FRONTEND_PORT = 7860
BACKEND_URL = f"http://localhost:{BACKEND_PORT}"

# 获取项目路径
root_dir = os.path.dirname(os.path.abspath(__file__))
core_dir = os.path.join(root_dir, "core")

# 存储进程引用
processes = []


def print_banner():
    """打印启动横幅"""
    print("=" * 60)
    print("       中医智能问答助手")
    print("=" * 60)
    print(f"后端服务：{BACKEND_URL}/v1/chat/completions")
    print(f"前端界面：http://localhost:{FRONTEND_PORT}")
    print("=" * 60)
    print("按 Ctrl+C 停止所有服务")
    print("=" * 60)


def wait_for_backend():
    """等待后端服务启动"""
    print("等待后端服务启动...")
    max_attempts = 30
    for i in range(max_attempts):
        try:
            import urllib.request
            # 检查后端服务是否响应（即使是 404 也表示服务已启动）
            response = urllib.request.urlopen(f"{BACKEND_URL}/docs", timeout=2)
            print("后端服务已就绪！")
            return True
        except Exception:
            # 任何响应都表示服务已启动
            try:
                import urllib.request
                urllib.request.urlopen(f"{BACKEND_URL}", timeout=1)
                print("后端服务已就绪！")
                return True
            except Exception:
                pass
            time.sleep(1)
            if i % 5 == 4:
                print(f"  等待中... ({i+1}/{max_attempts})")
    return False


def start_backend():
    """启动后端服务"""
    print("正在启动后端服务...")
    main_py = os.path.join(core_dir, "main.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = root_dir + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [sys.executable, main_py],
        env=env,
        cwd=root_dir
    )
    processes.append(proc)
    return proc


def start_frontend():
    """启动前端服务"""
    print("正在启动前端界面...")
    webui_py = os.path.join(core_dir, "webUI.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = root_dir + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [sys.executable, webui_py],
        env=env,
        cwd=root_dir
    )
    processes.append(proc)
    return proc


def cleanup(signum=None, frame=None):
    """清理所有进程"""
    print("\n正在停止所有服务...")
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    print("所有服务已停止。")
    sys.exit(0)


def main():
    """主函数"""
    print_banner()

    # 注册信号处理器
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    # 启动后端服务
    start_backend()

    # 等待后端服务就绪
    if not wait_for_backend():
        print("警告：后端服务启动超时，但将继续启动前端...")

    # 启动前端服务
    start_frontend()

    print("\n所有服务已启动！")
    print(f"请在浏览器中访问：http://localhost:{FRONTEND_PORT}")

    # 监控进程
    try:
        while True:
            time.sleep(1)
            # 检查进程是否仍然运行
            for i, proc in enumerate(processes):
                if proc.poll() is not None:
                    proc_type = "后端" if i == 0 else "前端"
                    print(f"警告：{proc_type}服务已退出，退出码：{proc.returncode}")
                    cleanup()
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
