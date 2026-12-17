#!/usr/bin/env bash
# 在宿主机上启动容器跑冒烟测试（tests/smoke_all.sh）。数据和模型按宿主机上的同一路径挂进容器。
#   bash tests/run_smoke_docker.sh                 # 全部
#   bash tests/run_smoke_docker.sh sft_full dpo     # 只跑指定的
# 用的是本目录（工作副本）里的 tools/ 和 tests/，只读挂到容器的 /opt/qwen_vl_ft_src，不用镜像里打包的那份，
# 改了脚本不用重建镜像就能测；只读挂载也不会在宿主机目录里留下 root 拥有的文件。
# PRE_CMD 可以在测试前执行一条命令（例如临时 pip install），用于排查问题。
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$HERE/docker/image.env" ] && source "$HERE/docker/image.env"   # 镜像名，格式见 docker/image.env.example
IMG="${IMG:-${IMAGE:?没有设置镜像名：cp docker/image.env.example docker/image.env 后填写，或 IMG=... bash $0}}"
DATA="${DATA:-/data/datasets}"
MODELS="${MODELS:-/data/models}"
CACHE="${CACHE:-/data/qwenvl_cache}"
SRC=/opt/qwen_vl_ft_src
mkdir -p "$CACHE/torch_extensions"
docker run --rm --gpus all --ipc=host --entrypoint bash \
  -e TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions" -e TRITON_CACHE_DIR="$CACHE/triton" -e PYTHONDONTWRITEBYTECODE=1 \
  -e MODEL="${MODEL:-$MODELS/Qwen3.5-0.8B}" -e MODEL_FA2="${MODEL_FA2:-$MODELS/Qwen3-VL-2B-Instruct}" \
  -e SMOKE="${SMOKE:-$DATA/qwen_vl_ft/_smoke}" -e OUT="${OUT:-$CACHE/smoke}" -e STEPS="${STEPS:-3}" \
  -e TOOLS="$SRC/tools" \
  -v "$DATA:$DATA" -v "$MODELS:$MODELS" -v "$CACHE:$CACHE" -v "$HERE:$SRC:ro" \
  "$IMG" -c "${PRE_CMD:-true} && bash $SRC/tests/smoke_all.sh $*"
