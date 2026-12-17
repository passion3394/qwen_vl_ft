#!/usr/bin/env bash
# 视频训练（README：Multi-image and video training；手册第 6.8 节；冒烟测试 sft_video）
# 数据：LLaVA-Video-178K 的 NExT-QA、ActivityNet-QA（0–60 秒）32,154 条，"video" 字段，问题里放 <video>。
# 必须给整数 --fps（不给会报 unsupported operand type(s) for *: 'float' and 'NoneType'）；--nframes 在 SFT 里不生效。
# 1 fps、每 2 帧一组、每组 128–256 个视觉 token：60 秒的视频约 4,000–8,000 个视觉 token，每卡 batch 1。
# 改分辨率时 --video_min_pixels 要不大于 --video_max_pixels。全参，ZeRO-3（显存不够换 zero3_offload.json，README）。
# 一轮约 250 步，默认跑满一轮。
#   MAX_STEPS=20 bash run/features/sft_video.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_video}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/video/video_sft_train.json" --image_folder "$D/video/videos" "${VID[@]}" \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS1[@]}" --max_steps "${STEPS:--1}" "$@"
