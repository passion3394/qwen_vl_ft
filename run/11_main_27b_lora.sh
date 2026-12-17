#!/usr/bin/env bash
# 主实验 2：Qwen3.5-27B LoRA，ZeRO-3，8 卡（手册第 5.3 节）。和 10_main_9b_full.sh 用同一份数据、同样的全局 batch。
# 语言模型用 LoRA（rank 64），视觉塔和 projector 全参训练（仓库 finetune_lora.sh 的做法）；
# 只想训练 LoRA：EXTRA_ARGS="--freeze_vision_tower True --freeze_merger True"。
# 估算：bf16 权重 55.6 GB 切到 8 卡每卡约 7 GB；每次前向、反向都要经 PCIe 收集一遍全部权重，一轮约 1.5–2 天。
#
#   MAX_STEPS=20 bash run/11_main_27b_lora.sh    # 试跑
#   bash run/11_main_27b_lora.sh                 # 正式训练
# 训练完先合并 LoRA 再评测：bash run/14_merge_lora.sh q35_27b_lora，然后 bash run/15_eval.sh q35_27b_lora_merged_Qwen3.5-27B
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

launch_train "${EXP:-q35_27b_lora}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M27" "${Q35[@]}" --use_liger_kernel True "${LORA[@]}" \
  --data_path "$D/mix/onevision_drivelm_train.json" --image_folder "$D" --preserve_media_token_whitespace True \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 1e-4 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" "$@"
