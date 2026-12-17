"""修复 transformers 5.3 中 Qwen3-VL / Qwen3.5 带视频 generate 时的 StopIteration / IndexError（get_rope_index）。

原因：这两个系列的处理器在每个时间段（2 帧）前插入时间戳文本，一段视频在 token 序列里被切成 T 段；
get_rope_index 每遇到一段视觉 token 就从 video_grid_thw 里取一行，所以要求 video_grid_thw 已按时间维拆成 T 行 [1, H, W]。
模型 forward 里会先拆再调用，但 generate 的 _prepare_position_ids_for_generation 直接把未拆的 [T, H, W] 传进去，
取完一行就没有了。补丁在调用 get_rope_index 前做同样的拆分。导入本模块即生效。
"""
import torch


def _split_video_grid(kwargs):
    grid = kwargs.get("video_grid_thw")
    if grid is not None and grid.numel() and bool((grid[:, 0] > 1).any()):
        grid = torch.repeat_interleave(grid, grid[:, 0], dim=0)
        grid[:, 0] = 1
        kwargs = dict(kwargs, video_grid_thw=grid)
    return kwargs


def _patch(module_name, class_names):
    import importlib

    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return
    for cls_name in class_names:
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls.get_rope_index, "_qvl_patched", False):
            continue
        orig = cls.get_rope_index

        def get_rope_index(self, *args, _orig=orig, **kwargs):
            return _orig(self, *args, **_split_video_grid(kwargs))

        get_rope_index._qvl_patched = True
        cls.get_rope_index = get_rope_index


# 只在 generate 路径上拆分：forward 里已经拆过的 [1, H, W] 不会被再次改动（T 都是 1）
_patch("transformers.models.qwen3_vl.modeling_qwen3_vl", ["Qwen3VLModel"])
_patch("transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe", ["Qwen3VLMoeModel"])
_patch("transformers.models.qwen3_5.modeling_qwen3_5", ["Qwen3_5Model"])
_patch("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", ["Qwen3_5MoeModel"])
