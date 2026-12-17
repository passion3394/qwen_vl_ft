#!/usr/bin/env bash
# 主实验 1：Qwen3.5-9B 全参微调，ZeRO-3，8 卡（手册第 5.2 节）。
# 数据：OneVision 30 万 + DriveLM 3.8 万（先跑 run/02_build_mix.sh），全局 batch 128，一轮约 2,640 步。
# 估算：每卡约 25–30 GB；一轮约 20 小时（以日志里的速度为准）。
# 磁盘：每个 checkpoint 约 155 GB（16-bit 模型 19 GB + DeepSpeed 分片的参数和优化器状态 135 GB），
#      默认保留最近 2 个，保存第 3 个时短暂需要约 470 GB；空间紧张时 SAVE_LIMIT=1 或 SAVE_STEPS=1000。
#
#   MAX_STEPS=20 bash run/10_main_9b_full.sh     # 先试跑 20 步看速度和显存（输出到 q35_9b_full_try）
#   bash run/10_main_9b_full.sh                  # 正式训练；在后台运行，中断后同名再跑会从最新 checkpoint 续训
#   bash run/status.sh q35_9b_full               # 进度、loss、显存峰值
# 训练完：bash run/15_eval.sh q35_9b_full
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

launch_train "${EXP:-q35_9b_full}" src/train/train_sft.py --deepspeed scripts/zero3.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True \
  --data_path "$D/mix/onevision_drivelm_train.json" --image_folder "$D" --preserve_media_token_whitespace True \
  --freeze_vision_tower False --freeze_llm False --freeze_merger False \
  --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" "$@"
