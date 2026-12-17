#!/usr/bin/env bash
# DeepSpeed ZeRO-2 + CPU offload（README：Deepspeed；手册第 3.4、6.1 节；冒烟测试 sft_zero2_offload）
# 全参训练，scripts/zero2_offload.json：每卡放一份完整的 bf16 参数（9B 约 19 GB），梯度和优化器状态放 CPU 内存。
# 注意：
#   - 9B 全参的 fp32 主权重、梯度和 Adam 状态约 155 GB，都在 CPU 内存里（锁页），机器内存要够。
#   - 这个配置没写 optimizer，用的是 HF 的 torch AdamW 在 CPU 上更新参数，比 DeepSpeed 的 CPU Adam 慢；
#     仓库按模块分组的学习率（--vision_lr、--merger_lr）有效。
# 数据：OneVision 单图，默认 STEPS=200 步（先看速度）。
#   MAX_STEPS=5 bash run/features/sft_zero2_offload.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_zero2_offload}" src/train/train_sft.py --deepspeed scripts/zero2_offload.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-200}" "$@"
