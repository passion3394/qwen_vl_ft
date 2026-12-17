#!/usr/bin/env bash
# 生成主实验的训练集和评测集（手册第 4.3、5.1 节），约 1 分钟：
#   $D/mix/onevision_drivelm_train.json   OneVision 混合数据抽 ONEVISION_N 条（默认 30 万）+ DriveLM 训练划分全部（37,630 条）
#   $D/mix/eval_chartqa_drivelm.json      ChartQA 500 条 + DriveLM 留出场景 300 条
# 路径都改成相对 $D，训练和评测时 --image_folder 填 $D。本机已经生成过，拷数据时一起拷过去就不用再跑。
set -euo pipefail
source "$(dirname "$0")/env.sh"

python "$TOOLS/build_mix.py" --data "$D" --onevision "${ONEVISION_N:-300000}"
