#!/usr/bin/env python3
"""Gradio WebUI（src/serve/app.py）的补丁版，参数与原入口相同，在仓库根目录下运行：
    cd /workspace/Qwen-VL-Series-Finetune
    python /workspace/qwen_vl_ft_tools/serve_app.py --model-path <合并后的模型> --disable_flash_attention

修复：
1. app.py 调用 demo.launch(show_api=False, ...)，Gradio 6 去掉了 show_api 参数，直接报 TypeError。
   镜像里的 Gradio 是 6.20.0（与 huggingface-hub 1.6.0 兼容的最新版），这里在调用前去掉这个参数。
2. 带视频对话时 generate 报 StopIteration（transformers 5.3 的问题，见 qwen_video_generate_patch.py）。
Qwen3.5 模型要加 --disable_flash_attention（app.py 默认用 Flash Attention 2）。
"""
import os
import runpy
import sys

REPO = os.environ.get("QWEN_VL_FT_REPO", "/workspace/Qwen-VL-Series-Finetune")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr  # noqa: E402

import qwen_video_generate_patch  # noqa: E402,F401

_orig_launch = gr.Blocks.launch


def _launch(self, *args, **kwargs):
    kwargs.pop("show_api", None)
    return _orig_launch(self, *args, **kwargs)


gr.Blocks.launch = _launch

if __name__ == "__main__":
    os.chdir(REPO)
    sys.argv[0] = os.path.join(REPO, "src", "serve", "app.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
