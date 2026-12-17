#!/usr/bin/env bash
# DoRA（README：LoRA/QLoRA；手册第 6.3 节；冒烟测试 sft_dora）
# 和 sft_lora.sh 相同，只加 --use_dora True（把权重拆成方向和幅度，LoRA 只更新方向；比 LoRA 慢一些、多占一点显存）。
# 和 sft_lora.sh 用同样的步数一起跑，对比 loss 和评测。合并方法和 LoRA 一样（run/14_merge_lora.sh）。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_dora.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_dora}" src/train/train_sft.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True "${LORA[@]}" --use_dora True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 1e-4 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
