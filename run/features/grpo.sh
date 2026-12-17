#!/usr/bin/env bash
# GRPO，不用 LoRA（README：Group Relative Policy Optimization (GRPO)；手册第 6.17 节；冒烟测试 grpo）
# 仓库 finetune_grpo.sh 的做法：冻结语言模型，训练视觉塔和 projector，ZeRO-3。
# 入口必须是 $TOOLS/train_grpo_patched.py（参数和 src/train/train_grpo.py 相同）：原入口在 ZeRO-3 + 梯度检查点下
# 报 CheckpointError，视频 GRPO 也跑不起来（手册第 8 节）。奖励函数自动换成 reward_funcs_mc.py（accuracy + format）。
# 数据：open-r1 的 7,673 道带图数学题，参考答案是 <answer> 里的内容。
# 每步 8 个提示 × 每个提示 8 条生成（每卡 4 条 × 8 卡 × 梯度累积 2 = 64，要能被 --num_generations 整除）。
# ZeRO-3 下生成每个 token 都要收集一次全部参数，生成很慢；默认 STEPS=200 步，先试跑看每步耗时。
# 9B 建议用 grpo_lora_reasoning.sh（LoRA + ZeRO-2，生成快得多）。
#   MAX_STEPS=3 bash run/features/grpo.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"
use_mc_rewards

launch_train "${EXP:-q35_9b_grpo}" "$TOOLS/train_grpo_patched.py" --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss True \
  --num_generations 8 --max_completion_length 512 --max_prompt_length 2048 --temperature 0.9 --beta 0.04 \
  --data_path "$D/r1/r1_grpo_train.json" --image_folder "$D/r1/images" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 5e-6 --merger_lr 5e-6 --vision_lr 1e-6 \
  "${BASE[@]}" --logging_steps 1 --save_steps 50 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --image_min_pixels $((128 * 32 * 32)) --image_max_pixels $((256 * 32 * 32)) --max_steps "${STEPS:-200}" "$@"
