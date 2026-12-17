#!/usr/bin/env bash
# 全参微调（README：Full-finetuning；手册第 6.2 节；冒烟测试 sft_full）
# 视觉塔、projector、语言模型都训练，三部分用不同学习率（仓库 finetune.sh：1e-5 / 1e-5 / 2e-6）。
# 数据：OneVision 单图 76 万条。默认只训练 STEPS=1000 步（12.8 万条）；STEPS=-1 跑满一轮（约 5,970 步）。
# DeepSpeed：ZeRO-3，每卡约 25–30 GB。checkpoint 每个约 155 GB（见 run/10_main_9b_full.sh 的说明）。
#   MAX_STEPS=20 bash run/features/sft_full.sh     # 试跑
#   bash run/features/sft_full.sh                  # 训练（后台）
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_full}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
