#!/usr/bin/env python3
"""带生成式评测的 SFT 入口（README「Evaluation during Training」第 2、3 步）。

不改仓库代码：导入 src/train/train_sft.py，把其中的 QwenSFTTrainer 换成自动传入 compute_metrics 的子类，
再调用原来的 train()。参数与 train_sft.py 完全相同，另加评测参数，例如：

    deepspeed /workspace/qwen_vl_ft_tools/train_sft_eval.py <train_sft.py 的参数> \\
        --eval_path eval.json --eval_strategy steps --eval_steps 500 \\
        --per_device_eval_batch_size 1 --generation_max_new_tokens 64 --prediction_loss_only False

指标：exact_match（规范化后完全相同）、contains（规范化后的参考答案出现在输出里）。
"""
import os
import re
import sys

REPO = os.environ.get("QWEN_VL_FT_REPO", "/workspace/Qwen-VL-Series-Finetune")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_video_generate_patch  # noqa: E402,F401  视频评测集 generate 时的 StopIteration

import train.train_sft as train_sft  # noqa: E402
from trainer import GenerativeEvalPrediction, QwenSFTTrainer  # noqa: E402


def _norm(s):
    s = (s or "").split("</think>")[-1]
    return re.sub(r"\s+", " ", s.strip().strip(".").lower())


def compute_metrics(eval_pred: GenerativeEvalPrediction):
    preds, refs = eval_pred.predictions, eval_pred.references
    n = max(len(preds), 1)
    return {
        "exact_match": sum(_norm(p) == _norm(r) for p, r in zip(preds, refs)) / n,
        "contains": sum(_norm(r) in _norm(p) for p, r in zip(preds, refs)) / n,
    }


class QwenSFTTrainerWithMetrics(QwenSFTTrainer):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("compute_metrics", compute_metrics)
        super().__init__(*args, **kwargs)


train_sft.QwenSFTTrainer = QwenSFTTrainerWithMetrics

if __name__ == "__main__":
    train_sft.train()
