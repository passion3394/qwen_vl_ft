#!/usr/bin/env bash
# 训练后的生成式评测（手册第 5.5 节）：每张卡放一份模型（27B 这种 bf16 超过 40 GB 的每两张卡一份），
# 评测集切片并行贪心解码，最后按数据来源算 exact_match、contains、token_f1。在后台运行。
#   bash run/15_eval.sh q35_9b_full                            # $RUNS 下的任务名，或模型目录
#   bash run/15_eval.sh "$M9"                                  # 原始模型，作基线
#   bash run/15_eval.sh q35_27b_lora_merged_Qwen3.5-27B        # LoRA 要先用 14_merge_lora.sh 合并
#   EVAL_DATA=$D/drivelm/drivelm_eval_300.json EVAL_FOLDER=$D/drivelm bash run/15_eval.sh ...
#   LIMIT=20 bash run/15_eval.sh ...                           # 每个分片只评 20 条，先试
# 结果在 $RUNS/eval_<名字>/metrics.json。中断后重跑同样的命令会跳过已经评完的样本。
# 提示的拼法、分辨率要和训练一致：默认按主实验（--preserve_media_token_whitespace True、每张图 256–1024 个视觉 token）；
# 训练时没加 preserve 的模型用 PRESERVE_WS=0，分辨率不同用 MIN_PIXELS / MAX_PIXELS。
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

[ $# -ge 1 ] || { sed -n '2,11p' "$0"; exit 1; }
model=$1
[ -d "$model" ] || model="$RUNS/$1"
[ -f "$model/config.json" ] || { echo "$model 不是模型目录（没有 config.json）"; exit 1; }
if [ -f "$model/adapter_config.json" ]; then
  echo "$model 是 LoRA 输出，先合并：bash $RUN_DIR/14_merge_lora.sh $1"
  exit 1
fi
model=$(cd "$model" && pwd)
data=${EVAL_DATA:-$D/mix/eval_chartqa_drivelm.json}
folder=${EVAL_FOLDER:-$D}
# 每份模型占几张卡：按权重文件大小
bytes=$(find "$model" -maxdepth 1 -name '*.safetensors' -printf '%s\n' | awk '{s += $1} END {print s + 0}')
per=${GPUS_PER_SHARD:-$([ "$bytes" -gt 40000000000 ] && echo 2 || echo 1)}
IFS=, read -r -a gl <<< "$(gpu_list)"
shards=$((${#gl[@]} / per))
[ "$shards" -ge 1 ] || { echo "GPU 不够：每份模型要 $per 张卡"; exit 1; }
name="eval_$(basename "$model")${EVAL_TAG:+_$EVAL_TAG}"
out="$RUNS/$name"
mkdir -p "$out"
args=(--model "$model" --data "$data" --image-folder "$folder" --num-shards "$shards" --out "$out"
      --min-pixels "${MIN_PIXELS:-$((256 * 32 * 32))}" --max-pixels "${MAX_PIXELS:-$((1024 * 32 * 32))}"
      --max-new-tokens "${MAX_NEW_TOKENS:-64}")
[ "${PRESERVE_WS:-1}" = 1 ] && args+=(--preserve-media-token-whitespace)
[ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
[ "$per" -gt 1 ] && args+=(--device-map auto)
{
  echo "set -e"
  for ((i = 0; i < shards; i++)); do
    devs=$(IFS=,; echo "${gl[*]:$((i * per)):$per}")
    printf 'CUDA_VISIBLE_DEVICES=%s python %q' "$devs" "$TOOLS/eval_generate.py"
    printf ' %q' "${args[@]}" --shard "$i"
    echo " > $(printf '%q' "$out/shard_$i.log") 2>&1 &"
  done
  echo 'fail=0; for p in $(jobs -p); do wait "$p" || fail=1; done'
  echo "[ \$fail = 0 ] || { echo '有分片失败，日志在 $out/shard_*.log'; tail -n 20 $(printf '%q' "$out")/shard_*.log; exit 1; }"
  printf 'python %q --merge %q\n' "$TOOLS/eval_generate.py" "$out"
} > "$out/eval.sh"
echo "评测 $model：$data，$shards 个分片，每份模型 $per 张卡 -> $out"
run_job "$name" bash "$out/eval.sh"
follow_job "$name"
