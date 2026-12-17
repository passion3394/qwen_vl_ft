#!/usr/bin/env bash
# 多图训练（README：Multi-image and video training；手册第 6.7 节；冒烟测试 sft_multi_image）
# 数据：Mantis-Instruct 的 5 个子集 88,552 条，"image" 是文件名列表，问题里放同样数量的 <image>（每条 1–9 张图）。
# 多图样本的视觉 token 是单图的几倍：每张图 128–512 个视觉 token，每卡 batch 1。全参，ZeRO-3。
# 一轮约 690 步（全局 batch 128），默认跑满一轮；STEPS=N 只训练 N 步。
#   MAX_STEPS=20 bash run/features/sft_multi_image.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_multi_image}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/multi_image/mantis_multi_image_train.json" --image_folder "$D/multi_image/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS1[@]}" "${IMG_MULTI[@]}" --max_steps "${STEPS:--1}" "$@"
