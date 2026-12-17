"""检查 transformers 5.3 下 Qwen3-VL / Qwen3.5 带视频的 generate 是否能跑（与仓库无关的最小复现）。

    python video_generate_check.py <模型目录> <视频文件> [--patch]

--patch：生成时把 video_grid_thw 按时间维拆成每段一行（与 forward 里的处理一致）再算 3D 位置编码。
"""
import sys

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

model_dir, video = sys.argv[1], sys.argv[2]
patch = "--patch" in sys.argv

if patch:
    sys.path.insert(0, "/workspace/qwen_vl_ft_tools")
    import qwen_video_generate_patch  # noqa: F401

processor = AutoProcessor.from_pretrained(model_dir)
model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0},
                                                    attn_implementation="sdpa").eval()
msgs = [{"role": "user", "content": [
    {"type": "video", "video": video, "min_pixels": 32 * 32 * 32, "max_pixels": 64 * 32 * 32, "fps": 1},
    {"type": "text", "text": "Describe the video in one sentence."}]}]
text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
_, videos, vkw = process_vision_info(msgs, return_video_kwargs=True, image_patch_size=16, return_video_metadata=True)
videos, metas = zip(*videos)
inputs = processor(text=[text], videos=list(videos), video_metadata=list(metas), return_tensors="pt", do_resize=False,
                   **vkw).to(model.device)
print("video_grid_thw", inputs["video_grid_thw"].tolist())
out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
print("GEN:", processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
