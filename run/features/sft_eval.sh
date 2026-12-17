#!/usr/bin/env bash
# 训练中的生成式评测（README：Evaluation during Training；手册第 6.12 节；冒烟测试 sft_eval）
# 入口换成 $TOOLS/train_sft_eval.py：参数和 train_sft.py 相同，自带 compute_metrics（exact_match、contains），
# 不用改仓库代码。评测集是 ChartQA 500 条单轮短答案，和训练集共用 --image_folder（都在 onevision/images 下）。
# ZeRO-3 下生成每个 token 都要收集一次全部参数，9B 评测 500 条要几十分钟，所以每 500 步才评一次；
# 想要更快的评测，训练完用 run/15_eval.sh。全参，ZeRO-3。
# 数据：OneVision 单图，默认 STEPS=1000 步（第 500、1000 步各评测一次）。
#   MAX_STEPS=20 EXTRA_ARGS="--eval_steps 10" bash run/features/sft_eval.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_sft_eval}" "$TOOLS/train_sft_eval.py" --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --eval_path "$D/onevision/eval_chartqa_500.json" \
  --eval_strategy steps --eval_steps 500 --per_device_eval_batch_size 1 \
  --generation_max_new_tokens 32 --prediction_loss_only False \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
