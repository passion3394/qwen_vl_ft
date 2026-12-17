#!/usr/bin/env bash
# 视频 GRPO（README：GRPO、video training；手册第 6.17 节；冒烟测试 grpo_video）
# 数据：LLaVA-Video 的选择题 12,339 条，参考答案是 <answer>选项字母</answer>，奖励比较字母（reward_funcs_mc.py）。
# 视频 GRPO 必须用 $TOOLS/train_grpo_patched.py：原入口在 generate 和计算 logprob 时都会报错（手册第 8 节）。
# 每条样本只能有一段视频。必须给整数 --fps。1 fps、每 2 帧一组、每组 64–128 个视觉 token（60 秒约 3,800 个），
# --max_prompt_length 4096 要能装下整个视频，不然提示被截断会报错。
# LoRA + ZeRO-2，只训练 LoRA。每步 8 个提示 × 8 条生成。默认 STEPS=300 步；一轮约 1,540 步。
#   MAX_STEPS=3 bash run/features/grpo_video.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"
use_mc_rewards

launch_train "${EXP:-q35_9b_grpo_video}" "$TOOLS/train_grpo_patched.py" --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss True "${LORA[@]}" \
  --num_generations 8 --max_completion_length 64 --max_prompt_length 4096 --temperature 0.9 --beta 0.04 \
  --data_path "$D/video/video_grpo_mc.json" --image_folder "$D/video/videos" \
  --video_min_pixels $((64 * 32 * 32)) --video_max_pixels $((128 * 32 * 32)) --fps 1 \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 1e-5 \
  "${BASE[@]}" --logging_steps 1 --save_steps 50 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 2 --max_steps "${STEPS:-300}" "$@"
