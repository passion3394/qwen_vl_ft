#!/usr/bin/env bash
# 视觉塔也用 LoRA（README：Enable finetuning vision_model while using LoRA；手册第 6.4 节；冒烟测试 sft_lora_vision）
# 仓库 finetune_lora_vision.sh 的做法：语言模型和视觉塔都加 LoRA（--vision_lora True），视觉塔、projector、语言模型
# 的原始权重都冻结（projector 包含在视觉塔里，也要冻结）；脚本注释要求这时关闭梯度检查点，所以显存比 sft_lora.sh 大，
# 每卡 batch 用 1。QLoRA 不能和视觉训练一起用（README）。DeepSpeed：ZeRO-2。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_lora_vision.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_lora_vision}" src/train/train_sft.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True "${LORA[@]}" --vision_lora True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 2e-4 \
  "${BASE[@]}" --gradient_checkpointing False "${BS1[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
