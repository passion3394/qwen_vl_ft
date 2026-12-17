#!/usr/bin/env bash
# 视频 DPO（README：DPO、video training；手册第 6.16 节；冒烟测试 dpo_video）
# 数据：LLaVA-Video 选择题转成的偏好对 12,339 条（正确选项 vs 随机错误选项），"video" + prompt 里的 <video>。
# 必须给整数 --fps；必须 --use_liger_loss False。视频 token 多，DPO 又要同时算 chosen 和 rejected，
# 所以语言模型用 LoRA（和冒烟测试一样），视觉塔和 projector 冻结。ZeRO-3。一轮约 97 步，默认 EPOCHS=2。
#   MAX_STEPS=10 bash run/features/dpo_video.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_dpo_video}" src/train/train_dpo.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_loss False "${LORA[@]}" \
  --dpo_loss sigmoid --beta 0.1 --precompute_ref_log_probs False \
  --data_path "$D/video/video_dpo_mc.json" --image_folder "$D/video/videos" "${VID[@]}" \
  --freeze_llm True --freeze_vision_tower True --freeze_merger True \
  --learning_rate 5e-6 \
  "${BASE[@]}" --num_train_epochs "${EPOCHS:-2}" --save_steps 100 "${BS1[@]}" --max_steps "${STEPS:--1}" "$@"
