#!/usr/bin/env bash
# 后台任务的公共函数，被 run/ 下的脚本、status.sh、stop.sh 引用（先 source env.sh 再 source 本文件）。
#
# 长任务用 setsid 放进新的会话和进程组，标准输入接 /dev/null，与启动它的终端完全脱离：
# 在终端里按 Ctrl+C、关闭或刷新网页终端都不会中断训练。停止用 bash run/stop.sh <任务名>。
# 每个任务一个目录 $RUNS/<任务名>/：
#   train.log   全部输出（deepspeed 各进程的 stdout / stderr）
#   gpu.csv     每 30 秒采一次各 GPU 的显存和利用率（status.sh 用它算显存峰值）
#   cmd.sh      完整的启动命令，复现或手动重跑用
#   pid         进程组号；exitcode 结束时写入退出码（stop.sh 停止时写 stopped）

job_pidfile() { echo "$RUNS/$1/pid"; }
job_rcfile() { echo "$RUNS/$1/exitcode"; }
job_log() { echo "$RUNS/$1/train.log"; }

# 任务在运行时打印进程组号并返回 0，否则返回 1。
# 要求进程的命令行里有这个任务的 pid 文件路径，避免 pid 被系统复用后误判；僵尸进程命令行为空，算不在运行。
job_pid() {
  local f pid cmd
  f=$(job_pidfile "$1")
  [ -s "$f" ] || return 1
  pid=$(cat "$f")
  cmd=$({ tr '\0' ' ' < "/proc/$pid/cmdline"; } 2> /dev/null) || return 1
  [[ $cmd == *"$f"* ]] || return 1
  echo "$pid"
}

# 打印某进程及其全部子孙进程的 pid（deepspeed 启动器 → 各 rank → DataLoader 子进程）
job_tree() {
  ps -e -o pid=,ppid= | awk -v root="$1" '
    { parent[$1] = $2 }
    END {
      keep[root] = 1
      do {
        changed = 0
        for (p in parent) if (!(p in keep) && (parent[p] in keep)) { keep[p] = 1; changed = 1 }
      } while (changed)
      for (p in keep) print p
    }'
}

alive_pids() {  # 从给出的 pid 里挑出还活着的（不算僵尸进程）
  local p s
  for p in "$@"; do
    s=$(ps -o stat= -p "$p" 2> /dev/null) || continue
    [[ $s == Z* ]] || echo "$p"
  done
}

warn_busy_gpus() {  # 要用的 GPU 上已有超过 2 GiB 显存占用时提醒（只提醒，不阻止启动）
  command -v nvidia-smi > /dev/null 2>&1 || return 0
  local busy
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2> /dev/null |
    awk -F', *' -v list=",$1," 'index(list, "," $1 ",") && $2 + 0 > 2048 {printf " GPU%s(%s MiB)", $1, $2}') || true
  if [ -n "$busy" ]; then
    echo "  注意：要用的 GPU 上已有显存占用:$busy。可能是别的任务或之前没退出干净的进程，用 nvidia-smi 确认"
  fi
}

# GRPO 用支持选项字母和 <answer> 标签的奖励函数：把 $TOOLS/reward_funcs_mc.py 复制成仓库的 src/train/reward_funcs.py
# （仓库会自动加载里面所有名字以 _reward 结尾的函数），原文件第一次替换时备份成 reward_funcs.py.orig
use_mc_rewards() {
  local f="$REPO/src/train/reward_funcs.py"
  cmp -s "$TOOLS/reward_funcs_mc.py" "$f" && return 0
  [ -f "$f.orig" ] || cp "$f" "$f.orig"
  cp "$TOOLS/reward_funcs_mc.py" "$f"
  echo "已把 $f 换成 $TOOLS/reward_funcs_mc.py（原文件备份在 $f.orig）"
}

port_for() {  # 按任务名取一个固定的 master_port，同时跑几个任务时不冲突
  echo $((29500 + $(printf '%s' "$1" | cksum | cut -d' ' -f1) % 2000))
}

# run_job <任务名> <命令...>
# 在 $REPO 目录下运行命令：默认后台运行（与终端脱离），FG=1 时在前台运行（调试用）。同名任务在运行时不重复启动。
run_job() {
  local name=$1
  shift
  local dir="$RUNS/$name" pidfile pid="" i
  pidfile=$(job_pidfile "$name")
  if pid=$(job_pid "$name"); then
    echo "[$name] 已在运行（进程组 $pid），不重复启动；要重启先 bash $RUN_DIR/stop.sh $name"
    return 1
  fi
  if ! command -v setsid > /dev/null 2>&1; then
    echo "缺少 setsid 命令（util-linux），无法让任务与终端脱离：apt-get install -y util-linux"
    return 1
  fi
  mkdir -p "$dir"
  rm -f "$pidfile" "$(job_rcfile "$name")"
  gpu_list > "$dir/gpus"
  [ -f "$dir/gpu.csv" ] || echo "timestamp, index, memory.used [MiB], utilization.gpu [%]" > "$dir/gpu.csv"
  JOB_LOG_OFFSET=$(stat -c %s "$dir/train.log" 2> /dev/null || echo 0)
  warn_busy_gpus "$(gpu_list)"
  printf '\n===== %s 启动 %s（GPU %s）=====\n' "$(date '+%F %T')" "$name" "$(gpu_list)" >> "$dir/train.log"
  # 包装进程：把自己的 pid（= 新会话、新进程组的编号）写进 pid 文件，后台采样显存，运行命令，结束时写退出码
  local wrapper='echo $$ > "$0"; d=${0%/pid}; cd "$REPO" || exit 1
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 30 >> "$d/gpu.csv" 2> /dev/null &
smi=$!
"$@"
rc=$?
kill $smi 2> /dev/null
echo $rc > "$d/exitcode"
exit $rc'
  if [ "${FG:-0}" = 1 ]; then
    bash -c "$wrapper" "$pidfile" "$@" 2>&1 | tee -a "$dir/train.log"
    return "${PIPESTATUS[0]}"
  fi
  setsid bash -c "$wrapper" "$pidfile" "$@" >> "$dir/train.log" 2>&1 < /dev/null &
  for i in $(seq 50); do
    pid=$(job_pid "$name") && break
    sleep 0.2
  done
  if [ -z "$pid" ]; then
    echo "[$name] 启动失败，$dir/train.log 的最后 30 行："
    tail -n 30 "$dir/train.log" | sed 's/^/    /'
    return 1
  fi
  echo "[$name] 已在后台启动：进程组 $pid，GPU $(gpu_list)，日志 $dir/train.log"
}

# launch_train <任务名> <入口脚本> [参数...]
# 用 deepspeed 启动器在 $REPO 下运行仓库的训练脚本（入口可以是 src/train/*.py 或 $TOOLS/*.py），输出目录是 $RUNS/<任务名>。
#   MAX_STEPS=N  试跑：任务名加 _try，只训练 N 步、每步打日志、不存中间 checkpoint（结束时仍会保存一次模型）
#   EXTRA_ARGS   追加在最后的参数（同名参数以最后一个为准），例如 EXTRA_ARGS="--learning_rate 5e-6"
#   GPUS=0,1,2,3 只用这几张卡；PORT 指定 master_port
# 后台启动后跟踪日志，直到出现第一个训练步（启动成功）、进程退出（打印报错）或超时（FOLLOW_MINUTES，默认 20 分钟）。
launch_train() {
  local name=$1 entry=$2
  shift 2
  local args=("$@") extra=()
  if [ -n "${MAX_STEPS:-}" ]; then
    name="${name}_try"
    args+=(--max_steps "$MAX_STEPS" --save_strategy no --load_best_model_at_end False --logging_steps 1)
  fi
  if [ -n "${EXTRA_ARGS:-}" ]; then
    read -r -a extra <<< "$EXTRA_ARGS"
    args+=("${extra[@]}")
  fi
  local dir="$RUNS/$name"
  local launcher=(deepspeed)
  if [ -n "${GPUS:-}" ]; then launcher+=(--include "localhost:$GPUS"); else launcher+=(--num_gpus "$NGPU"); fi
  launcher+=(--master_port "${PORT:-$(port_for "$name")}")
  local cmd=("${launcher[@]}" "$entry" --output_dir "$dir" "${args[@]}")
  local pid
  if pid=$(job_pid "$name"); then  # 先查是否在运行，免得把正在保存的 checkpoint 当成不完整的挪走
    echo "[$name] 已在运行（进程组 $pid），不重复启动；要重启先 bash $RUN_DIR/stop.sh $name"
    return 1
  fi
  mkdir -p "$dir"
  # 保存到一半就停掉的 checkpoint 没有 trainer_state.json，仓库会照样从它续训然后报 FileNotFoundError；
  # 改名挪开（不删除），从前一个完整的 checkpoint 续训。新名字不以 checkpoint- 开头，免得被 Trainer 当成旧 checkpoint 轮换删掉
  local c bad last
  for c in "$dir"/checkpoint-*; do
    [[ $(basename "$c") =~ ^checkpoint-[0-9]+$ ]] && [ -d "$c" ] || continue
    if [ ! -f "$c/trainer_state.json" ]; then
      bad="$dir/incomplete_$(basename "$c")_$(date +%m%d_%H%M%S)"
      mv "$c" "$bad"
      echo "[$name] $(basename "$c") 不完整（保存到一半就停了，没有 trainer_state.json），已改名为 $(basename "$bad")，不从它续训"
      echo "        它占 $(du -sh "$bad" 2> /dev/null | cut -f1)，确认没用后可以删掉"
    fi
  done
  last=$(cd "$dir" && ls -d checkpoint-* 2> /dev/null | grep -E '^checkpoint-[0-9]+$' | sort -t- -k2 -n | tail -n 1 || true)
  if [ -n "$last" ]; then
    echo "[$name] 输出目录里已有 $last，仓库会从它续训"
    echo "        （要从头训练，换一个任务名：EXP=新名字 bash $0）"
  fi
  {
    echo "# $(date '+%F %T') 启动的命令；手动重跑：bash $dir/cmd.sh"
    echo "cd $(printf '%q' "$REPO") && export PYTHONPATH=$(printf '%q' "$REPO/src")\${PYTHONPATH:+:\$PYTHONPATH}"
    printf '%q ' "${cmd[@]}"
    echo
  } > "$dir/cmd.sh"
  run_job "$name" "${cmd[@]}" || return 1
  [ "${FG:-0}" = 1 ] && return 0
  trap 'echo; echo "已停止查看，训练仍在后台运行。查看进度：bash $RUN_DIR/status.sh $name"; exit 130' INT
  follow_start "$name" $((${FOLLOW_MINUTES:-20} * 60))
}

# follow_start <任务名> <最长秒数>：打印本次启动后的关键日志，直到第一个训练步完成、进程退出或超时
follow_start() {
  local name=$1 seconds=$2 log rc
  log=$(job_log "$name")
  local deadline=$(($(date +%s) + seconds)) pos=${JOB_LOG_OFFSET:-0} size new total="" done_re
  local key='Traceback|Error|error:|Killing subprocess|exits with return code|Num examples|Total optimization steps|Total train batch size|Number of trainable parameters|out of memory|从.*续训|Continuing training'
  echo "等待第一个训练步（加载 9B 约 2–5 分钟，27B 约 5–15 分钟）……按 Ctrl+C 只停止查看，训练继续在后台运行。"
  while :; do
    size=$(stat -c %s "$log" 2> /dev/null || echo 0)
    if [ "$size" -gt "$pos" ]; then
      new=$(tail -c +$((pos + 1)) "$log" | head -c $((size - pos)) | tr '\r' '\n')
      pos=$size
      printf '%s\n' "$new" | grep -E "$key" | grep -v -E 'warn|Warn' | sed "s|^|[$name] |" | cut -c1-240 || true
      # 训练进度条的分母是总步数（日志里的 Total optimization steps），以此和加载权重、读数据的进度条区分
      [ -n "$total" ] || total=$(printf '%s\n' "$new" | grep -o 'Total optimization steps = [0-9,]*' | tail -n 1 | grep -o '[0-9,]*$' | tr -d , || true)
      done_re="^\{'loss'"
      [ -n "$total" ] && done_re=" [1-9][0-9]*/$total \\[|$done_re"
      if printf '%s\n' "$new" | grep -q -E "$done_re"; then
        printf '%s\n' "$new" | grep -E "$done_re" | tail -n 1 | cut -c1-200 | sed "s|^|[$name] |" || true
        echo "[$name] 启动成功，正在后台训练"
        break
      fi
    fi
    if ! job_pid "$name" > /dev/null; then
      rc=$(cat "$(job_rcfile "$name")" 2> /dev/null || echo "?")
      if [ "$rc" = 0 ]; then
        echo "[$name] 已经结束（退出码 0）"
      else
        echo "[$name] 进程已退出（退出码 $rc），$log 的最后 40 行："
        tail -n 40 "$log" | tr '\r' '\n' | tail -n 40 | sed 's/^/    /'
        return 1
      fi
      break
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "[$name] $((seconds / 60)) 分钟内还没有完成第一个训练步，进程仍在运行。最后 20 行："
      tail -n 20 "$log" | tr '\r' '\n' | tail -n 20 | sed 's/^/    /'
      echo "一直没有进展的话，可能卡在 NCCL 初始化：bash $RUN_DIR/stop.sh $name，export NCCL_P2P_DISABLE=1 后重试；NCCL_DEBUG=INFO 可以看通信日志"
      break
    fi
    sleep 5
  done
  echo "查看进度：bash $RUN_DIR/status.sh $name    完整日志：tail -f $log    停止：bash $RUN_DIR/stop.sh $name"
}

# follow_job <任务名>：打印任务本次启动后的全部输出，直到进程退出；返回任务的退出码（用于评测、合并等较短的任务）
follow_job() {
  local name=$1 log pos size
  if [ "${FG:-0}" = 1 ]; then  # 前台运行时输出已经打印过了
    return "$(cat "$(job_rcfile "$name")" 2> /dev/null || echo 1)"
  fi
  log=$(job_log "$name")
  pos=${JOB_LOG_OFFSET:-0}
  trap 'echo; echo "已停止查看，任务仍在后台运行。查看：bash $RUN_DIR/status.sh $name"; exit 130' INT
  while :; do
    size=$(stat -c %s "$log" 2> /dev/null || echo 0)
    if [ "$size" -gt "$pos" ]; then
      tail -c +$((pos + 1)) "$log" | head -c $((size - pos)) | tr '\r' '\n' | grep -v -E '^\s*$|it/s\]|s/it\]|Warning|warn\(' || true
      pos=$size
    fi
    job_pid "$name" > /dev/null || break
    sleep 3
  done
  return "$(cat "$(job_rcfile "$name")" 2> /dev/null || echo 1)"
}
