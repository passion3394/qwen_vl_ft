#!/usr/bin/env bash
# 合并 LoRA（手册第 6.14 节）：把 adapter 和 non_lora_state_dict.bin（视觉塔、projector）合进基础模型，
# 得到可以直接用 transformers / vLLM / WebUI / 15_eval.sh 加载的完整模型。在 CPU 上做，27B 要约 60 GB 内存、十几分钟。
#   bash run/14_merge_lora.sh q35_27b_lora                     # $RUNS 下的任务名，或 LoRA 输出目录（也可以是 checkpoint-N）
#   bash run/14_merge_lora.sh /path/to/lora_out /data/models/Qwen3.5-27B   # 第二个参数指定基础模型
# 基础模型默认从 adapter_config.json 的 base_model_name_or_path 读。输出 $RUNS/<任务名>_merged_<基础模型目录名>，
# 目录名带型号（GRPO、WebUI 按路径里的型号选处理方式）。SFT、DPO、GRPO 的 LoRA 输出都用这个合并。
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 1; }
src=$1
[ -d "$src" ] || src="$RUNS/$1"
src=$(cd "$src" && pwd)
# 仓库的合并脚本在目录里找不到 adapter 文件时，会把目录当完整模型加载、缺的权重随机初始化，照样写出结果并返回 0，
# 所以先检查
for f in adapter_config.json adapter_model.safetensors; do
  if [ ! -f "$src/$f" ]; then
    echo "$src 里没有 $f，不是 LoRA 输出（全参训练的输出不用合并，直接评测）"
    exit 1
  fi
done
base=${2:-$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$src/adapter_config.json")}
[ -d "$base" ] || { echo "基础模型目录 $base 不存在，用第二个参数指定"; exit 1; }
tag=$(basename "$src")
[[ $tag == checkpoint-* ]] && tag="$(basename "$(dirname "$src")")_$tag"
out="$RUNS/${tag}_merged_$(basename "$base")"
name="merge_$tag"
mkdir -p "$RUNS/$name"
cat > "$RUNS/$name/merge.sh" << EOF
set -o pipefail
python src/merge_lora_weights.py --model-path $(printf '%q' "$src") --model-base $(printf '%q' "$base") \\
  --save-model-path $(printf '%q' "$out") --safe-serialization 2>&1 | tee $(printf '%q' "$RUNS/$name/merge_output.txt") || exit 1
grep -q "Merging LoRA weights" $(printf '%q' "$RUNS/$name/merge_output.txt") || { echo "日志里没有 Merging LoRA weights，合并没有真正执行"; exit 3; }
echo "合并完成：$out"
EOF
echo "合并 $src + $base -> $out"
run_job "$name" bash "$RUNS/$name/merge.sh"
follow_job "$name"
