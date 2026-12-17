#!/usr/bin/env bash
# QLoRA（README：LoRA/QLoRA；手册第 6.3 节；冒烟测试 sft_qlora）
# 语言模型以 4-bit（NF4）加载，在上面训练 LoRA。不用 DeepSpeed，8 卡数据并行，每卡一份 4-bit 模型。
# README 的要求：QLoRA 不能同时训练视觉部分（视觉塔、projector 冻结），不能开 Liger。
# LoRA + 梯度检查点 + DDP 要关 find_unused_parameters。多卡 QLoRA 本机没有验证过，先试跑。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_qlora.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_qlora}" src/train/train_sft.py \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel False --bits 4 "${LORA[@]}" \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 1e-4 --ddp_find_unused_parameters False \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
