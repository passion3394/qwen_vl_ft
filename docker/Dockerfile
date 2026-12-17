# Qwen-VL-Series-Finetune 训练镜像：在 vllm-openai 0.11.0_3 上加一套独立的训练环境。
#
# 基础镜像：Ubuntu 22.04、Python 3.12、torch 2.8.0+cu128、nvcc 12.8、vLLM 0.11.0（transformers 4.57）。
# 仓库要求 transformers 5.3.0，与 vLLM 0.11 不兼容，所以训练环境装在 /opt/qwenvl 这个 venv 里，
# 安装步骤见 docker/install_train_env.sh（服务器换不了镜像时，也可以在现有容器里直接运行这个脚本）。
# PATH 里 venv 在前：python / pip / deepspeed 都是训练环境；vLLM 仍可用 /usr/bin/python3 -m vllm... 或 vllm 命令。
# 基础镜像名由 docker/build.sh 从 docker/image.env 读出后传入（--build-arg BASE_IMAGE=...），这里的默认值只是占位
ARG BASE_IMAGE=registry.example.com/your-namespace/vllm/vllm-openai:0.11.0_3
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    VENV=/opt/qwenvl \
    QWEN_VL_FT_REPO=/workspace/Qwen-VL-Series-Finetune \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
# 不全局设置 PYTHONPATH：仓库 src/ 里的模块名很通用（utils、dataset、trainer…），会干扰系统 Python。
# 仓库的训练脚本自己 export PYTHONPATH=src:$PYTHONPATH，在仓库根目录下运行即可。

COPY docker/ /opt/qwen_vl_ft_build/docker/
COPY tools/ /opt/qwen_vl_ft_build/tools/
COPY tests/ /opt/qwen_vl_ft_build/tests/
COPY data/prepare_datasets.py /opt/qwen_vl_ft_build/data/
COPY run/ /opt/qwen_vl_ft_build/run/
RUN bash /opt/qwen_vl_ft_build/docker/install_train_env.sh && rm -rf /root/.cache

ENV PATH=/opt/qwenvl/bin:${PATH}
WORKDIR /workspace/Qwen-VL-Series-Finetune
