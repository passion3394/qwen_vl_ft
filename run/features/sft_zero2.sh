#!/usr/bin/env bash
# DeepSpeed ZeRO-2（README：Deepspeed；手册第 3.4、6.1 节；冒烟测试 sft_zero2）
# ZeRO-2 只切梯度和优化器状态，每卡放一份完整的 bf16 参数。9B 全参每卡要约 50 GB，L20 放不下，
# 所以这里冻结语言模型，只训练视觉塔和 projector（和冒烟测试一样）。ZeRO-2 + LoRA 见 sft_lora.sh。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_zero2.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_zero2}" src/train/train_sft.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
