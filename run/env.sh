#!/usr/bin/env bash
# 路径和公共参数：run/ 下的脚本都 source 这个文件，脚本里不写死目录。
# 修改方式（优先级从高到低）：
#   1. 命令前临时指定：M9=/mnt/models/Qwen3.5-9B bash run/10_main_9b_full.sh
#   2. cp run/env.local.sh.example run/env.local.sh 后按机器修改
#   3. 下面的默认值（和镜像、训练手册里的路径一致）
#   容器重建后 run/ 下的改动会丢，可以把 env.local.sh 放在数据盘上，用 QWENVL_ENV_LOCAL=<路径> 指定
_RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR="$_RUN_DIR"
_ENV_LOCAL="${QWENVL_ENV_LOCAL:-$_RUN_DIR/env.local.sh}"
if [ -f "$_ENV_LOCAL" ]; then
  # shellcheck disable=SC1090
  source "$_ENV_LOCAL"
fi

# ---- 代码：镜像里仓库和工具脚本的位置
export REPO="${REPO:-/workspace/Qwen-VL-Series-Finetune}"
export TOOLS="${TOOLS:-/workspace/qwen_vl_ft_tools}"

# ---- 数据（手册第 4 节）：D 下是 prepare_datasets.py 转换好的各数据集；Food-101 原图单独放
export D="${D:-/data/datasets/qwen_vl_ft}"
export FOOD101="${FOOD101:-/data/datasets/food-101}"

# ---- 模型：run/00_download_models.sh 下载到这里。目录名要保留型号（Qwen3.5、Qwen3-VL），
#      仓库的 GRPO 按模型路径里的型号选择视频的处理方式
export MODELS="${MODELS:-/data/models}"
export M9="${M9:-$MODELS/Qwen3.5-9B}"
export M27="${M27:-$MODELS/Qwen3.5-27B}"
export M_QWEN3VL="${M_QWEN3VL:-$MODELS/Qwen3-VL-8B-Instruct}"

# ---- 输出：每个任务一个目录 $RUNS/<任务名>/（checkpoint、train.log、gpu.csv、cmd.sh）
export RUNS="${RUNS:-/data/qwenvl_runs}"

# ---- 运行环境
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/data/qwenvl_cache/torch_extensions}"  # DeepSpeed CPU Adam 编译缓存
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/data/qwenvl_cache/triton}"                    # Liger、fla 的 Triton 内核缓存
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"        # 减少显存碎片
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"   # 仓库的训练脚本要求 src 在 PYTHONPATH 里

# ---- GPU：默认用全部可见 GPU；GPUS=0,1,2,3 只用其中几张
gpu_count() {
  local n
  if [ -n "${GPUS:-}" ]; then
    n=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
  else
    n=$(nvidia-smi -L 2> /dev/null | grep -c '^GPU' || true)
  fi
  if [ "${n:-0}" -gt 0 ]; then echo "$n"; else echo 1; fi
}
gpu_list() {
  if [ -n "${GPUS:-}" ]; then echo "$GPUS"; else seq -s, 0 $(($(gpu_count) - 1)); fi
}
NGPU=$(gpu_count)
export NGPU

# ---- 全局 batch（每卡 batch × 卡数 × 梯度累积），8 卡默认 128
export GLOBAL_BATCH="${GLOBAL_BATCH:-128}"
_bs() {  # _bs <每卡 batch>：输出 --per_device_train_batch_size 和凑满 GLOBAL_BATCH 的梯度累积步数
  local per=$1 acc
  acc=$((GLOBAL_BATCH / (per * NGPU)))
  [ "$acc" -ge 1 ] || acc=1
  if [ $((acc * per * NGPU)) -ne "$GLOBAL_BATCH" ]; then
    echo "注意：GLOBAL_BATCH=$GLOBAL_BATCH 不能被 每卡 $per × $NGPU 卡 整除，实际全局 batch 为 $((acc * per * NGPU))" >&2
  fi
  echo --per_device_train_batch_size "$per" --gradient_accumulation_steps "$acc"
}
# shellcheck disable=SC2207
BS1=($(_bs 1))
# shellcheck disable=SC2207
BS2=($(_bs 2))

# ---- 公共训练参数（手册第 3.2 节）
# --log_level info：日志里会打印样本数、总步数和 Number of trainable parameters（可训练参数量）
# 每个 checkpoint 含优化器状态，用来续训：9B 全参约 135 GB，LoRA 很小；只保留最近 2 个
BASE=(--bf16 True --fp16 False --tf32 True --gradient_checkpointing True
      --lazy_preprocess True --remove_unused_columns False --dataloader_num_workers "${NUM_WORKERS:-8}"
      --report_to tensorboard --logging_steps 10 --log_level info
      --save_strategy steps --save_steps "${SAVE_STEPS:-500}" --save_total_limit "${SAVE_LIMIT:-2}"
      --weight_decay 0.1 --warmup_ratio 0.03 --lr_scheduler_type cosine --num_train_epochs "${EPOCHS:-1}")
# Qwen3.5 必须关 Flash Attention 2（README Training Notes）
Q35=(--disable_flash_attn2 True)
# 图像分辨率：Qwen3.5 / Qwen3-VL 每个视觉 token 对应 32×32 像素，这里每张图 256–1024 个视觉 token
IMG=(--image_min_pixels $((256 * 32 * 32)) --image_max_pixels $((1024 * 32 * 32)))
# 多图、驾驶 6 路相机：每张图 128–512 个视觉 token
IMG_MULTI=(--image_min_pixels $((128 * 32 * 32)) --image_max_pixels $((512 * 32 * 32)))
# 视频：每 2 帧一组，每组 128–256 个视觉 token，1 fps（--fps 必须是整数，不给会报错）
VID=(--video_min_pixels $((128 * 32 * 32)) --video_max_pixels $((256 * 32 * 32)) --fps 1)
# LoRA：只给语言模型的线性层加；embed_tokens 和 lm_head 不加（要加就两个一起加）
LORA=(--lora_enable True --lora_rank 64 --lora_alpha 128 --lora_dropout 0.05 --num_lora_modules -1
      --lora_namespan_exclude "['lm_head', 'embed_tokens']")
