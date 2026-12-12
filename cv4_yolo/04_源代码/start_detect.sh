#!/bin/bash

# 获取当前脚本所在目录
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 进入项目目录
cd "$PROJECT_DIR" || exit 1

# 激活 Python 虚拟环境（存在才激活，提交包内通常没有 .venv）
if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
fi

# 启动实时检测程序（默认 python3，可用 PYTHON 环境变量覆盖）
PYTHON="${PYTHON:-python3}"
"$PYTHON" "$PROJECT_DIR/realtime_detect.py" "$@"

# 程序退出后保留终端窗口
echo ""
echo "YOLO 实时检测程序已经结束。"
read -p "按回车键关闭窗口..."
