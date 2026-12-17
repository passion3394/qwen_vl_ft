#!/usr/bin/env bash
# 驾驶场景多图（README：Multi-image training；手册第 4.1、6.7 节；冒烟测试 sft_drivelm）
# 数据：DriveLM-nuScenes 训练划分 37,630 条（留出的 34 个场景不在里面，用来评测）。每条 6 路相机图像，
# 问题前写明相机名（CAM_FRONT: <image> ……），10 个问答拼成多轮对话（感知、预测、规划、行为）。
# --preserve_media_token_whitespace True 保留 <image> 前后的换行，让相机名和图像的对应关系不被吃掉。
# 每张图 128–512 个视觉 token（一条最多约 3,000 个），每卡 batch 1。全参，ZeRO-3。一轮约 295 步，默认 EPOCHS=2。
#   MAX_STEPS=20 bash run/features/sft_drivelm.sh
# 训练完在留出场景上评测：
#   EVAL_DATA=$D/drivelm/drivelm_eval_300.json EVAL_FOLDER=$D/drivelm MAX_PIXELS=$((512 * 32 * 32)) \
#     MIN_PIXELS=$((128 * 32 * 32)) bash run/15_eval.sh q35_9b_drivelm
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_drivelm}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/drivelm/drivelm_train_split.json" --image_folder "$D/drivelm" --preserve_media_token_whitespace True \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" --num_train_epochs "${EPOCHS:-2}" "${BS1[@]}" "${IMG_MULTI[@]}" --max_steps "${STEPS:--1}" "$@"
