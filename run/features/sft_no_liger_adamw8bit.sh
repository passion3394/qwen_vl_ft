#!/usr/bin/env bash
# 关 Liger kernel + 8-bit AdamW（README：Training optimized with liger kernel；手册第 6.9 节；冒烟测试 sft_no_liger_adamw8bit）
# 和 sft_full.sh 只差两个参数：--use_liger_kernel False、--optim adamw_bnb_8bit（bitsandbytes 的 8-bit Adam，
# 优化器状态从 8 字节/参数降到 2 字节/参数）。两个一起跑可以对比 Liger 对速度和显存的影响。
# Qwen3.5 词表 24.8 万，不开 Liger 时输出层的 logits 很占显存，这里每卡 batch 用 1。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_no_liger_adamw8bit.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_no_liger_adamw8bit}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel False --optim adamw_bnb_8bit \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS1[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
