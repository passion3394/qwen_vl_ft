#!/usr/bin/env bash
# LoRA，同时全参训练视觉塔和 projector（README：LoRA/QLoRA、Enable finetuning vision_model while using LoRA；
# 手册第 6.3、6.4 节；冒烟测试 sft_lora）
# 语言模型的线性层加 LoRA（rank 64、alpha 128），视觉塔和 projector 全参（仓库 finetune_lora.sh 的做法）。
# 只训练 LoRA：EXTRA_ARGS="--freeze_vision_tower True --freeze_merger True"。
# 输出目录里是 adapter_model.safetensors 和 non_lora_state_dict.bin（视觉塔、projector），推理前用 run/14_merge_lora.sh 合并。
# DeepSpeed：ZeRO-2（每卡放完整的 bf16 权重 19 GB，LoRA 的梯度和优化器状态很小）。
# 数据：OneVision 单图，默认 STEPS=1000 步。
#   MAX_STEPS=20 bash run/features/sft_lora.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

launch_train "${EXP:-q35_9b_lora}" src/train/train_sft.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" --use_liger_kernel True "${LORA[@]}" \
  --data_path "$D/onevision/single_image_train.json" --image_folder "$D/onevision/images" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --learning_rate 1e-4 --merger_lr 1e-5 --vision_lr 2e-6 \
  "${BASE[@]}" "${BS2[@]}" "${IMG[@]}" --max_steps "${STEPS:-1000}" "$@"
