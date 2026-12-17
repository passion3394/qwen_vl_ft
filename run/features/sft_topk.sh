#!/usr/bin/env bash
# 只解冻最后 k 层（README：Unfreeze only top-k layer；手册第 6.5 节；冒烟测试 sft_topk）
# 冻结语言模型和视觉塔，再解冻语言模型最后 4 层、视觉塔最后 2 个 block；projector 训练。
# README 要求用 --unfreeze_topk_llm / --unfreeze_topk_vision 时，对应部分先用 --freeze_llm True / --freeze_vision_tower True 冻住。
# 改层数：EXTRA_ARGS="--unfreeze_topk_llm 8"。DeepSpeed：ZeRO-3。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_topk.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_top4}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --unfreeze_topk_llm 4 --freeze_vision_tower True --unfreeze_topk_vision 2 --freeze_merger False \
  --learning_rate 1e-5 --vision_lr 2e-6 --merger_lr 1e-5 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
