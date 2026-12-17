#!/usr/bin/env bash
# 主实验的对照（可选）：Qwen3.5-9B LoRA，ZeRO-2（手册第 5.4 节）。
# 和 10_main_9b_full.sh 比“全参 vs LoRA”，和 11_main_27b_lora.sh 比“9B vs 27B”。LoRA 参数、数据、全局 batch 都相同。
# ZeRO-2 每卡放一份完整的 bf16 权重（19 GB），LoRA 的梯度和优化器状态很小，比 ZeRO-3 少了收集权重的通信。
#
#   MAX_STEPS=20 bash run/12_main_9b_lora.sh
#   bash run/12_main_9b_lora.sh
# 训练完：bash run/14_merge_lora.sh q35_9b_lora_mix，然后 bash run/15_eval.sh q35_9b_lora_mix_merged_Qwen3.5-9B
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

launch_train "${EXP:-q35_9b_lora_mix}" src/train/train_sft.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True "${LORA[@]}" \
  --data_path "$D/mix/onevision_drivelm_train.json" --image_folder "$D" --preserve_media_token_whitespace True \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 1e-4 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" "$@"
