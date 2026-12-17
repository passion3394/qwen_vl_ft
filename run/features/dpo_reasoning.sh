#!/usr/bin/env bash
# 带推理过程的 DPO（README：Reasoning Format 的 DPO 格式；手册第 6.11、6.16 节；冒烟测试 dpo_reasoning）
# 数据：MMPR 里以 “Final answer: …” 结尾的思维链对 6 万条，拆成 chosen_reasoning / chosen 和
# rejected_reasoning / rejected（两边都要有推理，或都没有）。--enable_reasoning True。
# 用到了镜像里补丁 0001 修过的代码（原代码每条样本都报 must provide both chosen_reasoning and rejected_reasoning）。
# 必须 --use_liger_loss False。全参，ZeRO-3。一轮约 470 步，默认跑满一轮。
#   MAX_STEPS=20 bash run/features/dpo_reasoning.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_dpo_reasoning}" src/train/train_dpo.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss False --enable_reasoning True \
  --dpo_loss sigmoid --beta 0.1 --precompute_ref_log_probs False \
  --data_path "$D/mmpr/mmpr_dpo_reasoning_train.json" --image_folder "$D/mmpr" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-6 --merger_lr 1e-6 --vision_lr 2e-7 \
  "${BASE[@]}" "${BS1[@]}" "${IMG[@]}" --max_steps "${STEPS:--1}" "$@"
