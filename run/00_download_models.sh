#!/usr/bin/env bash
# 下载训练用的模型到 $MODELS（目录名保留型号）。在后台运行，与终端脱离；中断后重跑会续传。
#   bash run/00_download_models.sh            # Qwen3.5-9B（约 19 GB）、Qwen3.5-27B（约 56 GB）
#   bash run/00_download_models.sh qwen3vl    # Qwen3-VL-8B-Instruct（约 17 GB；sft_flash_attn2、grpo_video_qwen3vl 用）
#   bash run/00_download_models.sh all        # 三个都下
# 慢的话：HF_ENDPOINT=https://hf-mirror.com bash run/00_download_models.sh
# 卡在某个文件不动（Xet 偶发问题）：bash run/stop.sh download_models，再 HF_HUB_DISABLE_XET=1 重跑（普通 HTTP）
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

case "${1:-qwen35}" in
  qwen35) list=("Qwen/Qwen3.5-9B=$M9" "Qwen/Qwen3.5-27B=$M27") ;;
  qwen3vl) list=("Qwen/Qwen3-VL-8B-Instruct=$M_QWEN3VL") ;;
  all) list=("Qwen/Qwen3.5-9B=$M9" "Qwen/Qwen3.5-27B=$M27" "Qwen/Qwen3-VL-8B-Instruct=$M_QWEN3VL") ;;
  *) echo "用法：bash $0 [qwen35|qwen3vl|all]"; exit 1 ;;
esac
dir="$RUNS/download_models"
mkdir -p "$dir"
{
  echo "set -e"
  for x in "${list[@]}"; do
    echo "echo \"== ${x%%=*} -> ${x#*=}\""
    echo "hf download $(printf '%q' "${x%%=*}") --local-dir $(printf '%q' "${x#*=}")"
  done
  echo "echo 下载完成"
} > "$dir/download.sh"
run_job download_models bash "$dir/download.sh"
follow_job download_models
