#!/usr/bin/env bash
# 在服务器上重新下载并转换数据（手册第 4.2 节），写到 $D。在后台运行，与终端脱离。
# 本机 /data/datasets/qwen_vl_ft 下已经有全部数据，能拷过去就不用跑这个（JSON 里都是相对路径）。
#   bash run/01_prepare_data.sh                          # 全部（约 93 GB，几个小时）
#   bash run/01_prepare_data.sh --only r1 food101_cls    # 只做部分；已完成的数据集会跳过，--force 重做
# 需要访问 Hugging Face（慢的话 HF_ENDPOINT=https://hf-mirror.com）和 Google Drive（DriveLM）；
# Food-101 要求 $FOOD101 下已有 train/、test/、classes.txt。
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

run_job prepare_data python "$TOOLS/data/prepare_datasets.py" --root "$D" "$@"
follow_job prepare_data
