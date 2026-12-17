#!/usr/bin/env bash
# 构建训练镜像。用法：bash docker/build.sh [镜像名]
# 基础镜像名和默认的镜像名在 docker/image.env 里（从 docker/image.env.example 复制后填写）；构建后在容器里跑一次环境检查（需要 GPU）。
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f docker/image.env ] && source docker/image.env
: "${BASE_IMAGE:?没有设置 BASE_IMAGE：cp docker/image.env.example docker/image.env 后填写，或 BASE_IMAGE=... bash docker/build.sh}"
IMAGE="${1:-${IMAGE:?没有设置 IMAGE：在 docker/image.env 里填写，或 bash docker/build.sh <镜像名>}}"
docker build -f docker/Dockerfile --build-arg BASE_IMAGE="$BASE_IMAGE" -t "$IMAGE" .
# 基础镜像的 ENTRYPOINT 是 /bin/bash，直接跑 python 要用 --entrypoint
docker run --rm --gpus all --ipc=host --entrypoint python "$IMAGE" /workspace/qwen_vl_ft_tools/check_env.py
echo "镜像已构建：$IMAGE"
