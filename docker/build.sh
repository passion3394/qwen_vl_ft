#!/usr/bin/env bash
# 构建训练镜像。用法：bash docker/build.sh [镜像名]
# 默认镜像名在基础镜像的仓库下加 tag 后缀；构建后在容器里跑一次环境检查（需要 GPU）。
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_IMAGE="${BASE_IMAGE:-micr.cloud.mioffice.cn/hdmap-namespace/vllm/vllm-openai:0.11.0_3}"
IMAGE="${1:-micr.cloud.mioffice.cn/hdmap-namespace/vllm/vllm-openai:0.11.0_3-qwenvlft-v1}"
docker build -f docker/Dockerfile --build-arg BASE_IMAGE="$BASE_IMAGE" -t "$IMAGE" .
# 基础镜像的 ENTRYPOINT 是 /bin/bash，直接跑 python 要用 --entrypoint
docker run --rm --gpus all --ipc=host --entrypoint python "$IMAGE" /workspace/qwen_vl_ft_tools/check_env.py
echo "镜像已构建：$IMAGE"
