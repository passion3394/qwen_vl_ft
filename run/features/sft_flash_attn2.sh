#!/usr/bin/env bash
# Flash Attention 2 开 / 关（README：Disable/enable Flash Attention 2；手册第 6.6 节；冒烟测试 sft_flash_attn2）
# Qwen3.5 必须关 FA2（README：会出 CUDA 错误），所以用 Qwen3-VL-8B-Instruct 对比：
#   FA2=1（默认）--disable_flash_attn2 False，任务名 q3vl_8b_fa2
#   FA2=0        --disable_flash_attn2 True（SDPA），任务名 q3vl_8b_sdpa
# 两次其他参数完全相同，比较 status.sh 里的速度和显存峰值。全参，ZeRO-3。
# 先下载模型：bash run/00_download_models.sh qwen3vl
# 数据：OneVision 单图，默认 STEPS=300 步（只为对比速度和显存）。
#   MAX_STEPS=20 bash run/features/sft_flash_attn2.sh && MAX_STEPS=20 FA2=0 bash run/features/sft_flash_attn2.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

if [ "${FA2:-1}" = 1 ]; then attn=(--disable_flash_attn2 False) tag=fa2; else attn=(--disable_flash_attn2 True) tag=sdpa; fi
launch_train "${EXP:-q3vl_8b_$tag}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M_QWEN3VL" "${attn[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-300}" "$@"
