#!/usr/bin/env bash
# 在 vllm-openai 0.11.0 系列镜像（Ubuntu 22.04、Python 3.12、torch 2.8.0+cu128、nvcc 12.8）里安装
# Qwen-VL-Series-Finetune 的训练环境。Dockerfile 调用它；服务器换不了镜像时，也可以在现有容器里直接运行：
#     bash docker/install_train_env.sh            # 需要 root（写 /opt 和 /workspace），约 10 分钟
#
# 训练环境装在独立的 venv（默认 /opt/qwenvl）里：
#   - 继承系统的 torch / torchvision / triton / CUDA 库（--system-site-packages），不重复安装；
#   - transformers 5.3.0、peft、trl、deepspeed 等装在 venv 里，覆盖系统里的旧版本；系统 Python 里的 vLLM 不受影响。
# 用法：source /opt/qwenvl/bin/activate，或直接用 /opt/qwenvl/bin/python、/opt/qwenvl/bin/deepspeed。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-/opt/qwenvl}"
REPO_URL="${REPO_URL:-https://github.com/2U1/Qwen-VL-Series-Finetune.git}"
REPO_COMMIT="${REPO_COMMIT:-67078206604820beb20bddbe24c94a0b4a4bd6d4}"
REPO_DIR="${QWEN_VL_FT_REPO:-/workspace/Qwen-VL-Series-Finetune}"
TOOLS_DIR="${TOOLS_DIR:-/workspace/qwen_vl_ft_tools}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0}"  # A100 / 3090 / L20 / H100
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1

python3 -c 'import sys, torch; assert sys.version_info[:2] == (3, 12) and torch.__version__.startswith("2.8.0"), (sys.version, torch.__version__)' \
  || { echo "需要 Python 3.12 + torch 2.8.0 的基础环境（vllm-openai 0.11.0 镜像）"; exit 1; }

echo "== 1/5 创建 venv $VENV"
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
PIP="$VENV/bin/pip"
PY="$VENV/bin/python"

echo "== 2/5 训练栈（版本与仓库 requirements.txt 一致）"
"$PIP" install -r "$HERE/requirements-train.txt"

echo "== 3/5 DeepSpeed 0.17.5，预编译 FusedAdam"
# 构建镜像时没有 GPU，DeepSpeed 默认会选 CPU 加速器、不编译 CUDA 算子，所以显式指定 cuda。
# CPU Adam（offload 配置用）按 CPU 指令集编译，留到训练机器上第一次使用时编译（约 40 秒）。
DS_ACCELERATOR=cuda DS_BUILD_FUSED_ADAM=1 "$PIP" install --no-build-isolation deepspeed==0.17.5
"$PY" -c "from deepspeed.git_version_info import installed_ops as o; assert o.get('fused_adam'), o; print('FusedAdam 已预编译')"

echo "== 4/5 预编译的 CUDA 扩展：Flash Attention 2、causal-conv1d（Qwen3.5 Gated DeltaNet 用）"
"$PIP" install \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
  https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.2/causal_conv1d-1.5.2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

echo "== 5/5 仓库代码（固定提交 ${REPO_COMMIT:0:8}）和辅助脚本"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR"
fi
git -C "$REPO_DIR" fetch --quiet origin || true
git -C "$REPO_DIR" checkout --quiet "$REPO_COMMIT"
# 对仓库源码的修复（见 docker/patches/*.patch 文件头），已打过的跳过
for p in "$HERE"/patches/*.patch; do
  [ -f "$p" ] || continue
  if git -C "$REPO_DIR" apply --reverse --check "$p" 2> /dev/null; then
    echo "  已打过补丁 $(basename "$p")"
  else
    git -C "$REPO_DIR" apply "$p" && echo "  打补丁 $(basename "$p")"
  fi
done
mkdir -p "$TOOLS_DIR"
cp -r "$HERE/../tools/." "$TOOLS_DIR/"
[ -d "$HERE/../tests" ] && cp -r "$HERE/../tests" "$TOOLS_DIR/"
# 数据下载转换脚本也放进去，服务器上不用另外传文件就能重新下载数据
[ -f "$HERE/../data/prepare_datasets.py" ] && mkdir -p "$TOOLS_DIR/data" && cp "$HERE/../data/prepare_datasets.py" "$TOOLS_DIR/data/"
# 训练示例脚本（run/README.md）
[ -d "$HERE/../run" ] && cp -r "$HERE/../run" "$TOOLS_DIR/" && chmod +x "$TOOLS_DIR"/run/*.sh "$TOOLS_DIR"/run/features/*.sh

"$PY" -c "import transformers, peft, trl, deepspeed, flash_attn, fla, causal_conv1d, liger_kernel, bitsandbytes, qwen_vl_utils, gradio, decord, av, math_verify; print('transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__, 'deepspeed', deepspeed.__version__)"
echo "安装完成。检查：$VENV/bin/python $TOOLS_DIR/check_env.py --warmup"
