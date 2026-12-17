#!/usr/bin/env python3
"""GRPO 入口（src/train/train_grpo.py）的补丁版，参数与原入口完全相同：
    deepspeed /workspace/qwen_vl_ft_tools/train_grpo_patched.py --deepspeed scripts/zero3.json <train_grpo.py 的参数>

修复四个问题（都在仓库提交 67078206 + transformers 5.3.0 + TRL 0.25.0 上复现过，第 3、4 个见文件后半部分）：

1. ZeRO-3 + 梯度检查点时反向报 `CheckpointError: Recomputed values ... have different metadata`。
   TRL 每次生成前关闭梯度检查点，生成后调用 `model.gradient_checkpointing_enable()` 重新打开但不传参数；
   transformers 5.3 不传参数时默认 use_reentrant=False，而仓库给 ZeRO-3 设的是 use_reentrant=True。
   非重入式检查点在 ZeRO-3 下重算时拿到的是已切分（形状为 [0]）的参数。ZeRO-2 不切分参数，不受影响。
   修复：不传参数时沿用该模型上一次显式设置的参数，没有设置过就用 use_reentrant=True。

2. 视频数据生成时报 StopIteration / IndexError（get_rope_index），见 qwen_video_generate_patch.py。
"""
import os
import sys

REPO = os.environ.get("QWEN_VL_FT_REPO", "/workspace/Qwen-VL-Series-Finetune")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import PreTrainedModel  # noqa: E402

import qwen_video_generate_patch  # noqa: E402,F401

_orig_enable = PreTrainedModel.gradient_checkpointing_enable


def _gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
    if gradient_checkpointing_kwargs is None:
        gradient_checkpointing_kwargs = dict(getattr(self, "_qvl_gc_kwargs", {"use_reentrant": True}))
    else:
        self._qvl_gc_kwargs = dict(gradient_checkpointing_kwargs)
    return _orig_enable(self, gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)


PreTrainedModel.gradient_checkpointing_enable = _gradient_checkpointing_enable

# ---------------------------------------------------------------------------------------------
# 3. 视频数据计算 logprob 时报 `The size of tensor a (2) must match the size of tensor b (5600)`。
#    仓库的 QwenGRPOTrainer._get_per_token_logps_and_entropies 对图像按每条样本的 patch 行数切分，
#    对视频却直接 pixel_values_videos[start:start+batch_size]，把“第几条样本”当成了“第几行 patch”。
#    这里重写这个方法：视频也按 video_grid_thw 算出每条样本的行范围再切（要求每条样本恰好一段视频）。
import torch  # noqa: E402
from trl.trainer.utils import entropy_from_logits, selective_log_softmax  # noqa: E402

import trainer.grpo_trainer as _qgt  # noqa: E402


def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                       compute_entropy=False, pixel_values=None, image_grid_thw=None, num_images=None,
                                       pixel_attention_mask=None, image_sizes=None, token_type_ids=None,
                                       pixel_values_videos=None, video_grid_thw=None, second_per_grid_ts=None,
                                       mm_token_type_ids=None):
    n = input_ids.size(0)
    batch_size = batch_size or n
    vid_rows = None
    if pixel_values_videos is not None and video_grid_thw is not None:
        if video_grid_thw.size(0) != n:
            raise NotImplementedError(f"视频 GRPO 要求每条样本恰好一段视频：{n} 条样本，{video_grid_thw.size(0)} 段视频")
        vid_rows = [0] + video_grid_thw.prod(dim=-1).cumsum(0).tolist()
    all_logps, all_entropies = [], []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        model_inputs = {"input_ids": input_ids[start:end], "attention_mask": attention_mask[start:end]}
        if image_grid_thw is not None and pixel_values is not None:
            rows_per_sample = torch.stack([s.sum() for s in torch.split(image_grid_thw.prod(dim=-1), num_images)])
            cum_rows = torch.cat([torch.tensor([0], device=rows_per_sample.device), rows_per_sample.cumsum(0)])
            model_inputs["pixel_values"] = pixel_values[cum_rows[start].item():cum_rows[end].item()]
            cum_imgs = torch.tensor([0] + list(num_images)).cumsum(0)
            model_inputs["image_grid_thw"] = image_grid_thw[cum_imgs[start]:cum_imgs[end]]
        elif pixel_values is not None:
            model_inputs["pixel_values"] = pixel_values[start:end]
        if vid_rows is not None:
            model_inputs["pixel_values_videos"] = pixel_values_videos[vid_rows[start]:vid_rows[end]]
            model_inputs["video_grid_thw"] = video_grid_thw[start:end]
        if second_per_grid_ts is not None:
            model_inputs["second_per_grid_ts"] = second_per_grid_ts[start:end]
        for key, val in (("mm_token_type_ids", mm_token_type_ids), ("pixel_attention_mask", pixel_attention_mask),
                         ("image_sizes", image_sizes), ("token_type_ids", token_type_ids)):
            if val is not None:
                model_inputs[key] = val[start:end]
        if "logits_to_keep" in self.model_kwarg_keys:
            model_inputs["logits_to_keep"] = logits_to_keep + 1
        model_inputs["use_cache"] = False
        logits = model(**model_inputs).logits[:, :-1, :][:, -logits_to_keep:, :] / self.temperature
        all_logps.append(selective_log_softmax(logits, input_ids[start:end, -logits_to_keep:]))
        if compute_entropy:
            with torch.no_grad():
                all_entropies.append(entropy_from_logits(logits))
    return torch.cat(all_logps, dim=0), (torch.cat(all_entropies, dim=0) if compute_entropy else None)


_qgt.QwenGRPOTrainer._get_per_token_logps_and_entropies = _get_per_token_logps_and_entropies

# ---------------------------------------------------------------------------------------------
# 4. 同样的报错也出在 TRL 的 _prepare_inputs：生成完一批后，TRL 先用 split_pixel_values_by_grid 把图像特征
#    按样本拆成列表，再打乱、按 steps_per_generation 切分。这个函数只处理 pixel_values / image_grid_thw，
#    pixel_values_videos 仍是“所有 patch 拼在一起”的张量，打乱时被当成按样本排列，只剩 batch_size 行。
#    补丁：视频特征也按 video_grid_thw 拆成每条样本一份，合并时再拼回去。
import trl.trainer.grpo_trainer as _tgt  # noqa: E402

_orig_split, _orig_unsplit = _tgt.split_pixel_values_by_grid, _tgt.unsplit_pixel_values_by_grid


def _split_pixel_values_by_grid(batch):
    batch = _orig_split(batch)
    pv, grid = batch.get("pixel_values_videos"), batch.get("video_grid_thw")
    if torch.is_tensor(pv) and torch.is_tensor(grid):
        n = batch["prompt_ids"].size(0) if torch.is_tensor(batch.get("prompt_ids")) else grid.size(0)
        if grid.size(0) != n:
            raise NotImplementedError(f"视频 GRPO 要求每条样本恰好一段视频：{n} 条样本，{grid.size(0)} 段视频")
        lengths = grid.prod(dim=-1).tolist()
        if sum(lengths) != pv.size(0):
            raise ValueError(f"video_grid_thw 对应 {sum(lengths)} 行，pixel_values_videos 有 {pv.size(0)} 行")
        batch = {**batch, "pixel_values_videos": list(torch.split(pv, lengths, dim=0)),
                 "video_grid_thw": list(torch.split(grid, 1, dim=0))}
    return batch


def _unsplit_pixel_values_by_grid(batch):
    batch = _orig_unsplit(batch)
    for key in ("pixel_values_videos", "video_grid_thw"):
        if isinstance(batch.get(key), list):
            batch = {**batch, key: torch.cat(batch[key], dim=0)}
    return batch


_tgt.split_pixel_values_by_grid = _split_pixel_values_by_grid
_tgt.unsplit_pixel_values_by_grid = _unsplit_pixel_values_by_grid

import train.train_grpo as train_grpo  # noqa: E402

if __name__ == "__main__":
    train_grpo.train()
