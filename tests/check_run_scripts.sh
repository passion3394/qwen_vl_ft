#!/usr/bin/env bash
# 在本机单卡上逐个运行 run/ 下的训练示例，确认参数、数据路径、入口都对（只跑 2 步，用小模型代替 9B / 27B）。
# 宿主机上运行：bash tests/check_run_scripts.sh [脚本名...]，例如 bash tests/check_run_scripts.sh sft_lora dpo
# 用工作副本里的 run/、tools/（只读挂到容器的 /opt/qwen_vl_ft_src），输出在 $CACHE/run_check/。
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${IMG:-micr.cloud.mioffice.cn/hdmap-namespace/vllm/vllm-openai:0.11.0_3-qwenvlft-v1}"
DATA="${DATA:-/data/datasets}"
MODELS="${MODELS:-/data/models}"
CACHE="${CACHE:-/data/qwenvl_cache}"
SRC=/opt/qwen_vl_ft_src
docker run --rm --gpus all --ipc=host --entrypoint bash \
  -e TOOLS="$SRC/tools" -e RUNS="$CACHE/run_check" -e PYTHONDONTWRITEBYTECODE=1 \
  -e TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions" -e TRITON_CACHE_DIR="$CACHE/triton" \
  -e M9="$MODELS/Qwen3.5-0.8B" -e M27="$MODELS/Qwen3.5-0.8B" -e M_QWEN3VL="$MODELS/Qwen3-VL-2B-Instruct" \
  -e D="$DATA/qwen_vl_ft" -e FOOD101="$DATA/food-101" \
  -v "$DATA:$DATA" -v "$MODELS:$MODELS" -v "$CACHE:$CACHE" -v "$HERE:$SRC:ro" \
  "$IMG" "$SRC/tests/check_run_scripts_inner.sh" "$@"
