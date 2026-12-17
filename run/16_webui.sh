#!/usr/bin/env bash
# WebUI 推理（手册第 6.15 节）：Gradio，默认端口 7860，在前台运行（Ctrl+C 退出）。
#   bash run/16_webui.sh q35_9b_full                     # $RUNS 下的任务名，或模型目录（LoRA 先合并）
#   FA2=1 bash run/16_webui.sh <Qwen3-VL 模型>            # 非 Qwen3.5 模型可以开 Flash Attention 2
# 服务器只有网页终端、没有开放端口时访问不到，改用 run/15_eval.sh 或 vLLM。
set -euo pipefail
source "$(dirname "$0")/env.sh"

[ $# -ge 1 ] || { sed -n '2,6p' "$0"; exit 1; }
model=$1
[ -d "$model" ] || model="$RUNS/$1"
[ -f "$model/adapter_config.json" ] && { echo "$model 是 LoRA 输出，先合并：bash $RUN_DIR/14_merge_lora.sh $1"; exit 1; }
args=(--model-path "$model")
[ "${FA2:-0}" = 1 ] || args+=(--disable_flash_attention)
cd "$REPO"
exec python "$TOOLS/serve_app.py" "${args[@]}"
