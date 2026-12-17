#!/usr/bin/env bash
# 视频 GRPO，Qwen3-VL 模型（README：GRPO、video training；手册第 6.17 节；冒烟测试 grpo_video_qwen3vl）
# 和 grpo_video.sh 相同，模型换成 Qwen3-VL-8B-Instruct、打开 Flash Attention 2。仓库按模型路径里的型号
# （Qwen3 / Qwen2.5）选视频的处理方式，模型目录名要保留型号。先下载：bash run/00_download_models.sh qwen3vl
# LoRA + ZeRO-2。默认 STEPS=300 步。
#   MAX_STEPS=3 bash run/features/grpo_video_qwen3vl.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"
use_mc_rewards

launch_train "${EXP:-q3vl_8b_grpo_video}" "$TOOLS/train_grpo_patched.py" --deepspeed scripts/zero2.json \
  --model_id "$M_QWEN3VL" --disable_flash_attn2 False --use_liger_loss True "${LORA[@]}" \
  --num_generations 8 --max_completion_length 64 --max_prompt_length 4096 --temperature 0.9 --beta 0.04 \
  --data_path "$D/video/video_grpo_mc.json" --image_folder "$D/video/videos" \
  --video_min_pixels $((64 * 32 * 32)) --video_max_pixels $((128 * 32 * 32)) --fps 1 \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 1e-5 \
  "${BASE[@]}" --logging_steps 1 --save_steps 50 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 2 --max_steps "${STEPS:-300}" "$@"
