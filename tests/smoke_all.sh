#!/usr/bin/env bash
# 冒烟测试：在容器里把 README「Supported Features」的每一项、每一种数据格式各跑几步（max_steps 很小），
# 确认能加载模型、读数据、前向反向、保存。只验证流程，不看效果。
#
# 用法（容器内，仓库根目录）：
#   bash /workspace/qwen_vl_ft_tools/tests/smoke_all.sh                 # 全部
#   bash /workspace/qwen_vl_ft_tools/tests/smoke_all.sh sft_full dpo     # 只跑指定的
# 环境变量：
#   MODEL      默认 /models/Qwen3.5-0.8B（Qwen3.5 系列都要 --disable_flash_attn2 True）
#   MODEL_FA2  测 Flash Attention 2 用的非 Qwen3.5 模型，默认 /models/Qwen3-VL-2B-Instruct
#   SMOKE      小数据集目录（tests/make_smoke_data.py 生成），默认 /data/qwen_vl_ft/_smoke
#   NGPU       GPU 数，默认全部可见 GPU
#   OUT        输出目录，默认 /tmp/qvl_smoke
set -uo pipefail
REPO="${QWEN_VL_FT_REPO:-/workspace/Qwen-VL-Series-Finetune}"
TOOLS="${TOOLS:-/workspace/qwen_vl_ft_tools}"
MODEL="${MODEL:-/models/Qwen3.5-0.8B}"
MODEL_FA2="${MODEL_FA2:-/models/Qwen3-VL-2B-Instruct}"
SMOKE="${SMOKE:-/data/qwen_vl_ft/_smoke}"
OUT="${OUT:-/tmp/qvl_smoke}"
NGPU="${NGPU:-$(python -c 'import torch; print(torch.cuda.device_count())')}"
STEPS="${STEPS:-3}"
cd "$REPO"
export PYTHONPATH=src:${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "$OUT"
folder() { python -c "import json,sys; print(json.load(open('$SMOKE/image_folders.json')).get(sys.argv[1], 'MISSING'))" "$1"; }

# 所有任务共用的参数：小图、短序列、几步就停、不存中间 checkpoint
COMMON=(--bf16 True --fp16 False --tf32 True --gradient_checkpointing True --report_to none
        --lazy_preprocess True --remove_unused_columns False --dataloader_num_workers 2 --logging_steps 1
        --max_steps "$STEPS" --save_strategy no --num_train_epochs 1 --learning_rate 1e-5
        --image_min_pixels $((64 * 32 * 32)) --image_max_pixels $((256 * 32 * 32)))
BS=(--per_device_train_batch_size 1 --gradient_accumulation_steps 1)

run() {  # run <名字> <训练脚本> <参数...>
  local name=$1 script=$2
  shift 2
  local log="$OUT/$name.log" t0=$SECONDS
  rm -rf "${OUT:?}/$name"
  echo "== $name"
  deepspeed --num_gpus "$NGPU" --master_port $((29600 + RANDOM % 300)) "$script" --output_dir "$OUT/$name" "$@" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "   OK（$((SECONDS - t0)) 秒）  $(grep -o "'train_loss': '[^']*'" "$log" | tail -1)  输出: $(ls "$OUT/$name" 2>/dev/null | tr '\n' ' ' | cut -c1-120)"
    echo "$name OK" >> "$OUT/summary.txt"
  else
    echo "   FAIL（退出码 $rc），日志 $log 最后 15 行："
    grep -v -i "warn" "$log" | tail -n 15 | sed 's/^/     /'
    echo "$name FAIL" >> "$OUT/summary.txt"
  fi
}

SFT=src/train/train_sft.py
declare -A T
T[sft_full]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)
  --freeze_vision_tower False --freeze_llm False --freeze_merger False --vision_lr 2e-6 --merger_lr 1e-5"
T[sft_zero2]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True --freeze_llm True --freeze_vision_tower False --freeze_merger False
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_zero3_offload]="$SFT --deepspeed scripts/zero3_offload.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_kernel True --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_zero2_offload]="$SFT --deepspeed scripts/zero2_offload.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_kernel True --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_no_liger_adamw8bit]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_kernel False --optim adamw_bnb_8bit --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_flash_attn2]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL_FA2 --disable_flash_attn2 False
  --use_liger_kernel True --lora_enable True --lora_rank 16 --lora_alpha 32
  --lora_namespan_exclude ['lm_head','embed_tokens'] --freeze_llm True --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_lora]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --lora_enable True --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --num_lora_modules -1
  --lora_namespan_exclude ['lm_head','embed_tokens'] --freeze_llm True --freeze_vision_tower False --freeze_merger False
  --learning_rate 1e-4 --vision_lr 2e-6 --merger_lr 1e-5
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_lora_vision]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --lora_enable True --vision_lora True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens']
  --freeze_llm True --freeze_vision_tower True --freeze_merger True --gradient_checkpointing False
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_dora]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --lora_enable True --use_dora True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens']
  --freeze_llm True --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_qlora]="$SFT --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel False --bits 4
  --lora_enable True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens']
  --freeze_llm True --freeze_vision_tower True --freeze_merger True
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_topk]="$SFT --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --freeze_llm True --freeze_vision_tower True --unfreeze_topk_llm 2 --unfreeze_topk_vision 2
  --data_path $SMOKE/single_image.json --image_folder $(folder single_image)"
T[sft_multi_image]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/multi_image.json --image_folder $(folder multi_image)"
T[sft_drivelm]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/drivelm.json --image_folder $(folder drivelm)
  --preserve_media_token_whitespace True --image_min_pixels $((32 * 32 * 32)) --image_max_pixels $((128 * 32 * 32))"
T[sft_video]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/video.json --image_folder $(folder video) --video_min_pixels $((64 * 32 * 32)) --video_max_pixels $((128 * 32 * 32)) --fps 1"
T[sft_mixed]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/mixed.json --image_folder $(folder mixed) --per_device_train_batch_size 2"
T[sft_text_only]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --data_path $SMOKE/text_only.json --image_folder $(folder text_only)"
T[sft_reasoning]="$SFT --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True --use_liger_kernel True
  --enable_reasoning True --data_path $SMOKE/sft_reasoning.json --image_folder $(folder sft_reasoning)"
T[sft_eval]="$TOOLS/train_sft_eval.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_kernel True --data_path $SMOKE/single_image.json --image_folder $(folder single_image)
  --eval_path $SMOKE/eval.json --eval_strategy steps --eval_steps 2 --per_device_eval_batch_size 1
  --generation_max_new_tokens 16 --prediction_loss_only False"
T[dpo]="src/train/train_dpo.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --dpo_loss sigmoid --beta 0.1 --precompute_ref_log_probs False --use_liger_loss False
  --freeze_vision_tower False --freeze_llm False --freeze_merger False
  --data_path $SMOKE/dpo.json --image_folder $(folder dpo)"
T[dpo_lora]="src/train/train_dpo.py --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss False --lora_enable True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens']
  --freeze_llm True --data_path $SMOKE/dpo.json --image_folder $(folder dpo)"
T[dpo_reasoning]="src/train/train_dpo.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss False --enable_reasoning True --data_path $SMOKE/dpo_reasoning.json --image_folder $(folder dpo_reasoning)"
T[dpo_video]="src/train/train_dpo.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss False --lora_enable True --lora_rank 16 --lora_alpha 32
  --lora_namespan_exclude ['lm_head','embed_tokens'] --freeze_llm True --data_path $SMOKE/video_dpo.json --image_folder $(folder video_dpo)
  --video_min_pixels $((64 * 32 * 32)) --video_max_pixels $((128 * 32 * 32)) --fps 1"
T[grpo]="$TOOLS/train_grpo_patched.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss True --num_generations 2 --per_device_train_batch_size 2 --max_completion_length 64 --max_prompt_length 1024
  --freeze_vision_tower False --freeze_llm True --freeze_merger False --learning_rate 5e-6
  --data_path $SMOKE/grpo.json --image_folder $(folder grpo)"
T[grpo_lora_reasoning]="$TOOLS/train_grpo_patched.py --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss False --enable_reasoning True --num_generations 2 --per_device_train_batch_size 2 --max_completion_length 64 --max_prompt_length 1024
  --lora_enable True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens'] --freeze_llm True
  --data_path $SMOKE/grpo.json --image_folder $(folder grpo)"
T[grpo_video]="$TOOLS/train_grpo_patched.py --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss True --num_generations 2 --per_device_train_batch_size 2 --max_completion_length 32 
  --freeze_llm True --data_path $SMOKE/video_grpo.json --image_folder $(folder video_grpo)
  --video_min_pixels $((32 * 32 * 32)) --video_max_pixels $((64 * 32 * 32)) --fps 1 --max_prompt_length 4096"
T[grpo_zero3_orig]="src/train/train_grpo.py --deepspeed scripts/zero3.json --model_id $MODEL --disable_flash_attn2 True
  --use_liger_loss True --num_generations 2 --per_device_train_batch_size 2 --max_completion_length 64 --max_prompt_length 1024
  --freeze_vision_tower False --freeze_llm True --freeze_merger False --data_path $SMOKE/grpo.json --image_folder $(folder grpo)"
T[grpo_video_qwen3vl]="$TOOLS/train_grpo_patched.py --deepspeed scripts/zero2.json --model_id $MODEL_FA2 --disable_flash_attn2 False
  --use_liger_loss True --num_generations 2 --per_device_train_batch_size 2 --max_completion_length 32 --max_prompt_length 4096
  --lora_enable True --lora_rank 16 --lora_alpha 32 --lora_namespan_exclude ['lm_head','embed_tokens'] --freeze_llm True
  --data_path $SMOKE/video_grpo.json --image_folder $(folder video_grpo)
  --video_min_pixels $((32 * 32 * 32)) --video_max_pixels $((64 * 32 * 32)) --fps 1"
T[cls]="src/train/train_cls.py --deepspeed scripts/zero2.json --model_id $MODEL --disable_flash_attn2 True
  --data_path $SMOKE/cls.json --image_folder $(folder cls) --eval_path $SMOKE/cls_eval.json --eval_image_folder $(folder cls_eval)
  --freeze_llm True --freeze_vision_tower False --freeze_merger False --loss_type focal_loss --focal_gamma 2.0
  --num_labels 10 --head_lr 4e-5 --mlp_head_dim 256 --eval_strategy steps --eval_steps $STEPS
  --metric_for_best_model eval_f1 --greater_is_better True --per_device_eval_batch_size 2"

ORDER=(sft_full sft_zero2 sft_zero3_offload sft_zero2_offload sft_no_liger_adamw8bit sft_flash_attn2 sft_lora
       sft_lora_vision sft_dora sft_qlora sft_topk sft_multi_image sft_drivelm sft_video sft_mixed sft_text_only
       sft_reasoning sft_eval dpo dpo_lora dpo_reasoning dpo_video grpo grpo_lora_reasoning grpo_video grpo_video_qwen3vl cls
       merge_lora merge_lora_grpo eval_generate webui)
SEL=("$@")
[ ${#SEL[@]} -eq 0 ] && SEL=("${ORDER[@]}")
: > "$OUT/summary.txt"

# 分类和 GRPO 需要改仓库里的两个文件，跑完恢复
python "$TOOLS/set_class_map.py" --repo "$REPO" --class-map "$SMOKE/../food101_cls/class_2_id_10cls.json" > /dev/null
cp src/train/reward_funcs.py "$OUT/reward_funcs.py.orig"
cp "$TOOLS/reward_funcs_mc.py" src/train/reward_funcs.py
trap 'python "$TOOLS/set_class_map.py" --repo "$REPO" --restore > /dev/null; cp "$OUT/reward_funcs.py.orig" src/train/reward_funcs.py' EXIT

for name in "${SEL[@]}"; do
  if [ "$name" = webui ]; then
    echo "== webui（Gradio，加载 merge_lora 合并出的模型）"
    PYTHONUNBUFFERED=1 timeout 300 python "$TOOLS/serve_app.py" --model-path "$OUT/merged" --disable_flash_attention > "$OUT/webui.log" 2>&1 &
    wpid=$!
    ok=0
    for _ in $(seq 120); do
      if [ "$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:7860/)" = 200 ]; then ok=1; break; fi
      kill -0 $wpid 2> /dev/null || break
      sleep 2
    done
    if [ $ok = 1 ]; then
      echo "   OK  http://127.0.0.1:7860/ 返回 HTTP 200"
      echo "webui OK" >> "$OUT/summary.txt"
    else
      echo "   FAIL，日志 $OUT/webui.log："
      tail -n 15 "$OUT/webui.log" | sed 's/^/     /'
      echo "webui FAIL" >> "$OUT/summary.txt"
    fi
    kill $wpid 2> /dev/null
    wait $wpid 2> /dev/null
    continue
  fi
  if [ "$name" = merge_lora ] || [ "$name" = merge_lora_grpo ]; then
    # merge_lora 合并 sft_lora 的输出（WebUI 和 eval_generate 用它），merge_lora_grpo 合并 grpo_lora_reasoning 的输出
    if [ "$name" = merge_lora ]; then src="$OUT/sft_lora" dst="$OUT/merged"; else src="$OUT/grpo_lora_reasoning" dst="$OUT/merged_grpo"; fi
    echo "== $name（合并 $(basename "$src") 的输出）"
    t0=$SECONDS
    rm -rf "$dst"
    # 目录里没有 adapter 文件时仓库的合并脚本会把它当完整模型加载、照样写出结果并返回 0，所以还要检查日志里有没有真正合并
    if python src/merge_lora_weights.py --model-path "$src" --model-base "$MODEL" \
        --save-model-path "$dst" --safe-serialization > "$OUT/$name.log" 2>&1 \
       && grep -q "Merging LoRA weights" "$OUT/$name.log" \
       && python - "$dst" >> "$OUT/$name.log" 2>&1 <<'EOF'
import sys, torch
from transformers import AutoModelForImageTextToText, AutoProcessor
m = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()
p = AutoProcessor.from_pretrained(sys.argv[1])
msgs = [{"role": "user", "content": [{"type": "text", "text": "Say hello in one word."}]}]
x = p.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                          enable_thinking=False).to("cuda")
out = m.generate(**x, max_new_tokens=8, do_sample=False)
print("GEN:", p.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
EOF
    then
      echo "   OK（$((SECONDS - t0)) 秒）  $(grep '^GEN:' "$OUT/$name.log")"
      echo "$name OK" >> "$OUT/summary.txt"
    else
      echo "   FAIL，日志 $OUT/$name.log："
      grep -v -i "warn" "$OUT/$name.log" | tail -n 15 | sed 's/^/     /'
      echo "$name FAIL" >> "$OUT/summary.txt"
    fi
    continue
  fi
  if [ "$name" = eval_generate ]; then
    echo "== eval_generate（merge_lora 合并出的模型，ChartQA 单图 + DriveLM 6 路相机，分 2 片后合并指标）"
    t0=$SECONDS
    rm -rf "$OUT/eval_generate"
    : > "$OUT/eval_generate.log"
    ok=1
    for i in 0 1; do
      python "$TOOLS/eval_generate.py" --model "$OUT/merged" --data "$SMOKE/eval_mix.json" --image-folder "$(folder eval_mix)" \
        --preserve-media-token-whitespace --num-shards 2 --shard $i --limit 4 --max-pixels $((256 * 32 * 32)) \
        --max-new-tokens 32 --out "$OUT/eval_generate" >> "$OUT/eval_generate.log" 2>&1 || ok=0
    done
    python "$TOOLS/eval_generate.py" --merge "$OUT/eval_generate" >> "$OUT/eval_generate.log" 2>&1 || ok=0
    if [ $ok = 1 ] && [ -f "$OUT/eval_generate/metrics.json" ]; then
      echo "   OK（$((SECONDS - t0)) 秒）  $(grep '^ALL' "$OUT/eval_generate.log")"
      echo "eval_generate OK" >> "$OUT/summary.txt"
    else
      echo "   FAIL，日志 $OUT/eval_generate.log："
      grep -v -i "warn" "$OUT/eval_generate.log" | tail -n 15 | sed 's/^/     /'
      echo "eval_generate FAIL" >> "$OUT/summary.txt"
    fi
    continue
  fi
  [ -n "${T[$name]:-}" ] || { echo "未知测试 $name"; continue; }
  # shellcheck disable=SC2086
  set -- ${T[$name]}
  script=$1
  shift
  run "$name" "$script" "${COMMON[@]}" "${BS[@]}" "$@"
done
echo
echo "通过 $(grep -c ' OK' "$OUT/summary.txt") / $(wc -l < "$OUT/summary.txt")"
grep FAIL "$OUT/summary.txt" || true
