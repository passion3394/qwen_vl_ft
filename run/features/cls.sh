#!/usr/bin/env bash
# 图像分类（README：Classification Finetuning；手册第 6.13 节；冒烟测试 cls）
# 数据：Food-101，训练 75,750 张、测试 25,250 张，101 类；JSON 里的图像路径相对 $FOOD101。
# 仓库要求在 src/dataset/cls_dataset.py 里写死 CLASS_2_ID，这里先用 set_class_map.py 按类别表改写
# （第一次修改时备份原文件，恢复：python $TOOLS/set_class_map.py --repo $REPO --restore），--num_labels 要等于类别数。
# 冻结语言模型，训练视觉塔、projector 和分类头（MLP），交叉熵损失；每轮结束在测试集上评测，保留 F1 最好的模型，
# 连续 2 轮不提升就提前停止。ZeRO-2，每卡 batch 8，3 轮共约 1,780 步。
# 想快一点用 10 类：CLS=10 bash run/features/cls.sh（7,500 张，3 轮约 175 步）
#   MAX_STEPS=20 bash run/features/cls.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$(dirname "$0")/../launch_lib.sh"

if [ "${CLS:-101}" = 10 ]; then tag=_10cls n=10; else tag="" n=101; fi
trial=()  # 试跑时不评测（否则停下时会在 2.5 万张测试图上评测一遍）、不保留最好的模型，提前停止也要关掉
[ -n "${MAX_STEPS:-}" ] && trial=(--early_stopping_patience 0 --eval_strategy no)
python "$TOOLS/set_class_map.py" --repo "$REPO" --class-map "$D/food101_cls/class_2_id$tag.json"
# shellcheck disable=SC2207
BS8=($(_bs 8))
launch_train "${EXP:-q35_9b_cls_food101$tag}" src/train/train_cls.py --deepspeed scripts/zero2.json \
  --model_id "$M9" "${Q35[@]}" \
  --data_path "$D/food101_cls/food101${tag}_train.json" --image_folder "$FOOD101" \
  --eval_path "$D/food101_cls/food101${tag}_test.json" --eval_image_folder "$FOOD101" \
  --freeze_llm True --freeze_vision_tower False --freeze_merger False \
  --num_labels "$n" --loss_type cross_entropy --mlp_head_dim 512 --mlp_head_dropout 0.1 \
  --learning_rate 3e-5 --head_lr 4e-5 --vision_lr 6e-6 --merger_lr 2e-5 --weight_decay 0.02 --warmup_ratio 0.05 \
  --bf16 True --tf32 True --gradient_checkpointing True --lazy_preprocess True --remove_unused_columns False --dataloader_num_workers "${NUM_WORKERS:-8}" \
  "${BS8[@]}" --num_train_epochs "${EPOCHS:-3}" --per_device_eval_batch_size 8 \
  --eval_strategy epoch --save_strategy epoch --save_total_limit 2 --load_best_model_at_end True \
  --metric_for_best_model eval_f1 --greater_is_better True --early_stopping_patience 2 \
  --image_min_pixels $((128 * 32 * 32)) --image_max_pixels $((256 * 32 * 32)) \
  --report_to tensorboard --logging_steps 10 --log_level info --max_steps "${STEPS:--1}" "${trial[@]}" "$@"
