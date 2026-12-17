#!/usr/bin/env bash
# DPO 全参（README：Direct Preference Optimization (DPO)；手册第 6.16 节；冒烟测试 dpo）
# 数据：MMPR 偏好对 20 万条（prompt 含 <image>、chosen、rejected）。换成 RLAIF-V（主要针对幻觉）：
#   DPO_DATA=$D/mmpr/rlaif_v_dpo_train.json bash run/features/dpo.sh
# 必须 --use_liger_loss False：TRL 0.25 的 Liger DPO 只调用语言模型部分，图像信息会丢掉（手册第 6.9 节）。
# 学习率比 SFT 小一个数量级；--beta 越小越偏离参考模型。参考模型在 ZeRO-3 下也切开放，9B 每卡多约 2.4 GB。
# 全参，ZeRO-3，每卡 batch 1（chosen、rejected 各一条）。默认 STEPS=1000 步；STEPS=-1 跑满一轮（约 1,560 步）。
#   MAX_STEPS=20 bash run/features/dpo.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_dpo}" src/train/train_dpo.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss False \
  --dpo_loss sigmoid --beta 0.1 --precompute_ref_log_probs False \
  --data_path "${DPO_DATA:-$D/mmpr/mmpr_dpo_train.json}" --image_folder "$D/mmpr" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-6 --merger_lr 1e-6 --vision_lr 2e-7 \
  "${BASE[@]}" "${BS1[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
