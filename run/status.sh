#!/usr/bin/env bash
# 查看任务：是否在运行、训练进度（步数、已用 / 剩余时间）、最新 loss、可训练参数量、显存峰值；
# 结束的任务给出 train_runtime 和吞吐；异常退出的打印日志最后几行。最后列出各 GPU 当前的利用率和显存。
#   bash run/status.sh                  # $RUNS 下的全部任务
#   bash run/status.sh q35_9b_full      # 只看指定的
set -uo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch_lib.sh"

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  for d in "$RUNS"/*/; do
    [ -f "$d/train.log" ] && names+=("$(basename "$d")")
  done
fi
if [ ${#names[@]} -eq 0 ]; then
  echo "RUNS=$RUNS 下还没有任务"
  exit 0
fi

for n in "${names[@]}"; do
  dir="$RUNS/$n"
  log="$dir/train.log"
  if [ ! -f "$log" ]; then
    echo "== $n：没有 $log"
    continue
  fi
  rc=$(cat "$(job_rcfile "$n")" 2> /dev/null || true)
  running=0
  if pid=$(job_pid "$n"); then
    st="运行中（进程组 $pid）"
    running=1
  elif [ "$rc" = stopped ]; then
    st="已用 stop.sh 停止（同名再次启动会从最新的 checkpoint 续训）"
  elif [ "$rc" = 0 ]; then
    st="已完成"
  elif [ -n "$rc" ]; then
    st="已退出，退出码 $rc"
  else
    st="未在运行（被强制结束，或机器 / 容器重启过）"
  fi
  echo "== $n：$st"
  # 只看最近一次启动之后的日志
  start=$(grep -n '^===== .* 启动 ' "$log" | tail -n 1 | cut -d: -f1)
  recent=$(tail -n +"${start:-1}" "$log" | tr '\r' '\n')
  printf '%s\n' "$recent" | grep -o 'Number of trainable parameters = [0-9,]*' | tail -n 1 | sed 's/^/   可训练参数 /'
  total=$(printf '%s\n' "$recent" | grep -o 'Total optimization steps = [0-9,]*' | tail -n 1 | grep -o '[0-9,]*$' | tr -d ,)
  [ -n "$total" ] && echo "   总步数 $total"
  # 训练进度条的分母是总步数，以此和加载权重、评测的进度条区分；日志里还没有总步数时不显示进度
  prog=""
  if [ -n "$total" ]; then
    prog=$(printf '%s\n' "$recent" | grep -E " [0-9]+/$total \[[0-9:]+<" | tail -n 1 | sed -E 's/^.*\| *([0-9]+\/[0-9]+ \[[^]]*\]).*$/\1/')
  fi
  [ -n "$prog" ] && echo "   进度 $prog"
  printf '%s\n' "$recent" | grep -E "^\{'loss'" | tail -n 1 | cut -c1-200 | sed 's/^/   最新 /'
  printf '%s\n' "$recent" | grep -E "'eval_[a-z_]+'" | tail -n 1 | cut -c1-200 | sed 's/^/   最近评测 /'
  printf '%s\n' "$recent" | grep -E "'train_runtime'" | tail -n 1 | cut -c1-220 | sed 's/^/   结束 /'
  # 显存峰值（gpu.csv 每 30 秒一行；只统计这个任务用的 GPU）
  if [ -f "$dir/gpu.csv" ]; then
    gpus=$(cat "$dir/gpus" 2> /dev/null || gpu_list)
    awk -F', *' -v list=",$gpus," 'NR > 1 && index(list, "," $2 ",") {
        if ($3 + 0 > peak[$2]) peak[$2] = $3 + 0 }
      END {
        n = 0; for (g in peak) { n++; if (peak[g] > mx) { mx = peak[g]; gmx = g }; if (mn == "" || peak[g] < mn) mn = peak[g] }
        if (n) printf "   显存峰值 %.1f GiB（GPU%s），各卡最低 %.1f GiB（nvidia-smi 已用显存，30 秒采样）\n", mx / 1024, gmx, mn / 1024
      }' "$dir/gpu.csv"
  fi
  # 评测任务（15_eval.sh）：各分片的进度和合并后的指标
  for s in "$dir"/shard_*.log; do
    [ -f "$s" ] || continue
    grep -E '^\[shard [0-9]+\]' "$s" | tail -n 1 | sed 's/^/   /'
  done
  if [ -f "$dir/metrics.json" ]; then
    python -c 'import json, sys
for g, m in json.load(open(sys.argv[1])).items():
    print(f"   {g:36s} n={m[\"n\"]:<5d} exact={m[\"exact_match\"]:.3f} contains={m[\"contains\"]:.3f} token_f1={m[\"token_f1\"]:.3f}")' \
      "$dir/metrics.json"
  fi
  if [ "$running" = 0 ] && [ "$rc" != 0 ] && [ "$rc" != stopped ]; then
    echo "   $log 的最后 15 行："
    tail -n 15 "$log" | tr '\r' '\n' | tail -n 15 | cut -c1-240 | sed 's/^/     /'
  elif [ "$running" = 1 ] && [ -z "$prog" ]; then
    tail -n 2 "$log" | tr '\r' '\n' | grep -v -E '^\s*$' | tail -n 2 | cut -c1-200 | sed 's/^/   /'
  fi
done
if command -v nvidia-smi > /dev/null 2>&1; then
  echo "== GPU（编号, 利用率, 已用显存, 总显存）"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2> /dev/null | sed 's/^/   /'
fi
