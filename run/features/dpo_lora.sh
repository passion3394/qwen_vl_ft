#!/usr/bin/env bash
# DPO + LoRA（README：DPO、LoRA；手册第 6.16 节；冒烟测试 dpo_lora）
# 语言模型用 LoRA，参考模型就是关掉 adapter 的同一个模型，不额外占显存；视觉塔和 projector 全参训练。
# 数据和 dpo.sh 相同（DPO_DATA 可换成 RLAIF-V）。必须 --use_liger_loss False。ZeRO-2。
# 默认 STEPS=1000 步。输出用 run/14_merge_lora.sh 合并。
#   MAX_STEPS=20 bash run/features/dpo_lora.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_dpo_lora}" src/train/train_dpo.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss False "${LORA[@]}" \
  --dpo_loss sigmoid --beta 0.1 --precompute_ref_log_probs False \
  --data_path "${DPO_DATA:-$D/mmpr/mmpr_dpo_train.json}" --image_folder "$D/mmpr" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 5e-6 --merger_lr 1e-6 --vision_lr 2e-7 \
  "${BASE[@]}" "${BS1[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
