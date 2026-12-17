#!/usr/bin/env bash
# DeepSpeed ZeRO-3 + CPU offload（README：Deepspeed；手册第 3.4、6.1 节；冒烟测试 sft_zero3_offload）
# 和 sft_full.sh 一样的全参训练，只换成 scripts/zero3_offload.json：参数和优化器状态放 CPU 内存，显存最省、速度最慢。
# 注意：
#   - 9B 全参要约 170 GB 锁页内存（参数、梯度、Adam 状态每参数约 16–18 字节），机器内存不够会被 OOM killer 杀掉。
#   - zero3_offload.json 里写了 optimizer，DeepSpeed 会自己建 AdamW（CPU Adam），仓库按模块分组的学习率不生效：
#     视觉塔、projector 也用 --learning_rate，--vision_lr / --merger_lr 被忽略。
#   - 第一次运行要编译 CPU Adam（约 40 秒，缓存在 $TORCH_EXTENSIONS_DIR）。
# 数据：OneVision 单图，默认 STEPS=200 步（offload 很慢，先看速度）。
#   MAX_STEPS=5 bash run/features/sft_zero3_offload.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_zero3_offload}" src/train/train_sft.py --deepspeed scripts/zero3_offload.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-200}" "$@"
