#!/usr/bin/env bash
# 纯文本数据（README：Mixed-modality dataset 的一种；手册第 6.10 节；冒烟测试 sft_text_only）
# 数据：OneVision 的两个纯文本子集 magpie_pro(l3_80b_st)、Evol-Instruct-GPT4-Turbo，共 44 万条，没有图像。
# 视觉塔收不到梯度，所以冻结视觉塔和 projector，只训练语言模型。全参，ZeRO-3。
# 默认 STEPS=1000 步；STEPS=-1 跑满一轮（约 3,460 步）。
#   MAX_STEPS=20 bash run/features/sft_text_only.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_text_only}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/text_only_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower True --freeze_llm False --freeze_merger True \
  --learning_rate 1e-5 \
  "${BASE[@]}" "${BS2[@]}" --max_steps "${STEPS:-1000}" "$@"
