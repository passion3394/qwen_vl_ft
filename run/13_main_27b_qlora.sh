#!/usr/bin/env bash
# 主实验的对照（可选）：Qwen3.5-27B QLoRA，不用 DeepSpeed，8 卡数据并行（手册第 5.4 节）。
# 每卡放一份 4-bit 模型（约 17–19 GB）。README 要求 QLoRA 不能同时训练视觉部分、不能开 Liger。
# LoRA + 梯度检查点 + DDP 要关掉 find_unused_parameters，否则多卡时可能报 “Expected to mark a variable ready only once”。
# 本机只在单卡上验证过 QLoRA，8 卡数据并行没有验证过，先用 MAX_STEPS 试跑。
#
#   MAX_STEPS=20 bash run/13_main_27b_qlora.sh
#   bash run/13_main_27b_qlora.sh
# 训练完：bash run/14_merge_lora.sh q35_27b_qlora，然后评测合并后的模型
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

launch_train "${EXP:-q35_27b_qlora}" src/train/train_sft.py \
  --model_id "$M27" "${Q35[@]}" --use_liger_kernel False --bits 4 "${LORA[@]}" \
  --data_path "$D/mix/onevision_drivelm_train.json" --image_folder "$D" --preserve_media_token_whitespace True \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 1e-4 --ddp_find_unused_parameters False \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" "$@"
