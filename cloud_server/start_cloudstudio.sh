#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Video Subtitle Extractor - Cloud Studio GPU 一键部署与启动脚本
# 适用环境: Tencent Cloud Studio GPU 工作空间 (Linux + NVIDIA CUDA)
# 用法:
#   bash cloud_server/start_cloudstudio.sh
# 可选环境变量:
#   PORT=8000                 服务端口 (默认 8000)
#   VSE_API_KEY="your-secret" 接口密钥 (可选，留空则免密访问)
#   VSE_DEFAULT_LANG="ch"     预热语言 (默认 ch)
#   VSE_DEFAULT_MODE="auto"   预热模式 (auto / fast / accurate)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"

echo "============================================================"
echo "  Video Subtitle Extractor - Cloud Studio GPU 推理服务部署"
echo "============================================================"

# 1. 检测 NVIDIA GPU 与 CUDA 版本
CUDA_TAG="cu118"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[1/4] 检测到 NVIDIA GPU:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    CUDA_VER=$(nvidia-smi | grep -oP 'CUDA Version:\s*\K[0-9]+\.[0-9]+' | head -n1 || true)
    echo "      驱动支持最高 CUDA 版本: ${CUDA_VER:-未知}"
    if [[ -n "${CUDA_VER}" ]]; then
        MAJOR="${CUDA_VER%%.*}"
        MINOR="${CUDA_VER#*.}"
        if (( MAJOR > 12 )) || (( MAJOR == 12 && MINOR >= 6 )); then
            CUDA_TAG="cu126"
        elif (( MAJOR == 12 && MINOR >= 3 )); then
            CUDA_TAG="cu123"
        else
            CUDA_TAG="cu118"
        fi
    fi
else
    echo "[警告] 未检测到 nvidia-smi，将以 CPU 模式启动（请确认在 Cloud Studio 中选择了 GPU 规格！）"
fi

# 2. 检查并安装支持 CUDA 的 PaddlePaddle GPU 版本
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

echo "[2/4] 检查 PaddlePaddle GPU 环境 (目标 CUDA: ${CUDA_TAG})..."
NEED_PADDLE_GPU=0
if ! "${PYTHON_BIN}" -c "import paddle; assert paddle.is_compiled_with_cuda() and len(paddle.static.cuda_places()) > 0" >/dev/null 2>&1; then
    NEED_PADDLE_GPU=1
fi

if [[ "${NEED_PADDLE_GPU}" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "      正在安装 paddlepaddle-gpu (${CUDA_TAG})..."
    "${PYTHON_BIN}" -m pip install --upgrade pip -i "${PIP_MIRROR}" || true
    "${PYTHON_BIN}" -m pip install paddlepaddle-gpu \
        -i "https://www.paddlepaddle.org.cn/packages/stable/${CUDA_TAG}/" || \
    "${PYTHON_BIN}" -m pip install paddlepaddle-gpu \
        -i "https://www.paddlepaddle.org.cn/packages/stable/cu118/"
else
    echo "      PaddlePaddle GPU 已就绪，跳过安装。"
fi

# 3. 安装 FastAPI / PaddleOCR 等后端依赖
echo "[3/4] 安装推理后端依赖..."
"${PYTHON_BIN}" -m pip install -r "${SCRIPT_DIR}/requirements.txt" -i "${PIP_MIRROR}"

# 4. 启动 FastAPI 推理服务
echo "[4/4] 启动云端 GPU 推理服务 (0.0.0.0:${PORT})..."
echo ""
echo "------------------------------------------------------------"
echo "  Cloud Studio 使用提示："
echo "  1. 启动后在 Cloud Studio 右下角/端口面板中找到端口 ${PORT}"
echo "  2. 点击「预览/公开访问」复制外网 URL（如 https://xxxx-${PORT}.preview.cloudstudio.work）"
echo "  3. 在本地字幕提取器「高级设置 -> 云端 GPU 加速」中填入该 URL 并点击「测试连接」"
echo "------------------------------------------------------------"
echo ""

cd "${SCRIPT_DIR}"
exec "${PYTHON_BIN}" -m uvicorn server:app --host 0.0.0.0 --port "${PORT}" --workers 1
