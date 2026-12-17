#!/usr/bin/env bash
# check_run_scripts.sh 在容器里调用的部分：每个示例 FG=1 MAX_STEPS=2 前台运行，记录通过 / 失败。
set -uo pipefail
R=/opt/qwen_vl_ft_src/run
export FG=1 MAX_STEPS=2 GLOBAL_BATCH=4 NUM_WORKERS=2
SMALL_IMG="--image_min_pixels 65536 --image_max_pixels 262144"
SMALL_VID="--video_min_pixels 32768 --video_max_pixels 65536"
GRPO_SMALL="--num_generations 2 --max_completion_length 32 --per_device_train_batch_size 2 --gradient_accumulation_steps 1"
# 每个脚本额外的参数：单卡 24 GB 上用小图、少生成；2B 全参放不下，FA2 测试冻结语言模型
declare -A X=(
  [sft_flash_attn2]="$SMALL_IMG --freeze_llm True"
  [sft_video]="$SMALL_VID" [dpo_video]="$SMALL_VID"
  [grpo]="$SMALL_IMG $GRPO_SMALL" [grpo_lora_reasoning]="$SMALL_IMG $GRPO_SMALL"
  [grpo_video]="$SMALL_VID $GRPO_SMALL" [grpo_video_qwen3vl]="$SMALL_VID $GRPO_SMALL"
  [cls]="$SMALL_IMG --per_device_train_batch_size 2"
)
ALL=(10_main_9b_full 11_main_27b_lora 12_main_9b_lora 13_main_27b_qlora
     sft_full sft_zero3_offload sft_zero2_offload sft_zero2 sft_no_liger_adamw8bit sft_flash_attn2
     sft_lora sft_lora_vision sft_dora sft_qlora sft_topk sft_multi_image sft_drivelm sft_video
     sft_mixed sft_text_only sft_reasoning sft_eval
     dpo dpo_lora dpo_reasoning dpo_video grpo grpo_lora_reasoning grpo_video grpo_video_qwen3vl cls
     14_merge_lora 15_eval)
SEL=("$@")
[ ${#SEL[@]} -eq 0 ] && SEL=("${ALL[@]}")
mkdir -p "$RUNS"
summary="$RUNS/summary.txt"
: > "$summary"
for s in "${SEL[@]}"; do
  t0=$SECONDS
  case $s in
    14_merge_lora) cmd=(bash "$R/14_merge_lora.sh" q35_9b_lora_try) ;;
    15_eval) cmd=(env LIMIT=3 MIN_PIXELS=65536 MAX_PIXELS=262144 MAX_NEW_TOKENS=16 bash "$R/15_eval.sh" q35_9b_lora_try_merged_Qwen3.5-0.8B) ;;
    [0-9]*) cmd=(env EXTRA_ARGS="${X[$s]:-$SMALL_IMG}" bash "$R/$s.sh") ;;
    *) cmd=(env EXTRA_ARGS="${X[$s]:-$SMALL_IMG}" bash "$R/features/$s.sh") ;;
  esac
  echo "== $s"
  "${cmd[@]}" > "$RUNS/$s.out" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "   OK（$((SECONDS - t0)) 秒）$(tr '\r' '\n' < "$RUNS/$s.out" | grep -o "'train_loss': '[^']*'" | tail -n 1)"
    echo "$s OK" >> "$summary"
  else
    echo "   FAIL（退出码 $rc），$RUNS/$s.out 的最后 12 行："
    tr '\r' '\n' < "$RUNS/$s.out" | grep -v -i warn | tail -n 12 | cut -c1-220 | sed 's/^/     /'
    echo "$s FAIL" >> "$summary"
  fi
done
echo "通过 $(grep -c ' OK' "$summary") / $(wc -l < "$summary")"
grep FAIL "$summary" || true
