#!/usr/bin/env bash
# 带推理过程的 SFT（README：Dataset Preparation 的 Reasoning Format；手册第 6.11 节；冒烟测试 sft_reasoning）
# 数据：multimodal-open-r1-8k-verified 7,673 道带图数学题，推理在 gpt 回答的 "reasoning" 字段，答案在 "value"
# （<answer>…</answer>）。--enable_reasoning True 时有推理的样本提示以 <think>\n 结尾，损失从推理正文算起。
# 不要在数据里手动拼 <think>。全参，ZeRO-3。一轮约 60 步，默认 EPOCHS=3。
#   MAX_STEPS=10 bash run/features/sft_reasoning.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_reasoning}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True --enable_reasoning True \
  --data_path "$D/r1/r1_sft_reasoning_train.json" --image_folder "$D/r1/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" --num_train_epochs "${EPOCHS:-3}" --save_steps 60 "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:--1}" "$@"
