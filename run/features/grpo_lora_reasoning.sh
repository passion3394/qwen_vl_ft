#!/usr/bin/env bash
# GRPO + LoRA + 推理（README：GRPO、LoRA、Reasoning Format；手册第 6.11、6.17 节；冒烟测试 grpo_lora_reasoning）
# 9B 推荐的 GRPO 做法：LoRA + ZeRO-2，每卡放完整权重，生成快；参考模型是关掉 adapter 的同一个模型。
# --enable_reasoning True：提示以 <think>\n 结尾，模型先写推理再写 <answer>；--max_completion_length 要留够推理长度。
# 默认只训练 LoRA；要连视觉塔和 projector 一起训练：
#   EXTRA_ARGS="--freeze_vision_tower False --freeze_merger False --vision_lr 2e-6 --merger_lr 1e-5"
# （GRPO + LoRA 时这两个开关靠镜像里的补丁 0002 才生效，日志里会有 Re-enabled N vision tower / merger parameter tensors）
# 入口是 $TOOLS/train_grpo_patched.py，奖励函数自动换成 reward_funcs_mc.py。
# 每步 8 个提示 × 8 条生成（每卡 4 × 8 卡 × 梯度累积 2 = 64）。默认 STEPS=300 步；一轮约 960 步。
# 输出用 run/14_merge_lora.sh 合并。
#   MAX_STEPS=3 bash run/features/grpo_lora_reasoning.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"
use_mc_rewards

launch_train "${EXP:-q35_9b_grpo_lora}" "$TOOLS/train_grpo_patched.py" --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss True "${LORA[@]}" --enable_reasoning True \
  --num_generations 8 --max_completion_length 1024 --max_prompt_length 2048 --temperature 0.9 --beta 0.04 \
  --data_path "$D/r1/r1_grpo_train.json" --image_folder "$D/r1/images" \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 1e-5 \
  "${BASE[@]}" --logging_steps 1 --save_steps 50 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --image_min_pixels $((128 * 32 * 32)) --image_max_pixels $((256 * 32 * 32)) --max_steps "${STEPS:-300}" "$@"
