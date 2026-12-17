#!/usr/bin/env bash
# 图文混合数据（README：Mixed-modality dataset；手册第 6.10 节；冒烟测试 sft_mixed）
# 数据：OneVision 图像样本 45 万 + 纯文本样本 5 万混在一起（mixed_image_text_train.json）。一个 batch 里可以既有带图
# 样本又有纯文本样本，仓库会给纯文本 batch 补一个假图像，ZeRO-3 下也不会卡住（README 2025/02/18）。
# 图像和视频混在一个数据集里时要换成 zero2.json（仓库 finetune_video.sh 的注释）。全参，ZeRO-3。
# 默认 STEPS=1000 步；STEPS=-1 跑满一轮（约 3,910 步）。
#   MAX_STEPS=20 bash run/features/sft_mixed.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_mixed}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/mixed_image_text_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
