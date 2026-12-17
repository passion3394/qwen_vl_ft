#!/usr/bin/env python3
"""从已转换好的数据里各取几十条，做冒烟测试用的小数据集（只写 JSON，图像 / 视频仍指向原目录）。

    python make_smoke_data.py --root /data/datasets/qwen_vl_ft --out /data/datasets/qwen_vl_ft/_smoke
"""
import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/data/datasets/qwen_vl_ft")
ap.add_argument("--out", default="/data/datasets/qwen_vl_ft/_smoke")
ap.add_argument("-n", type=int, default=32)
ap.add_argument("--only", nargs="*", default=None, help="只重新生成这几份（名字见 SETS），其他文件不动")
args = ap.parse_args()
root, out = Path(args.root), Path(args.out)
out.mkdir(parents=True, exist_ok=True)

# 名字: (源文件, image_folder, 过滤条件)
SETS = {
    "single_image": ("onevision/single_image_train.json", "onevision/images", lambda d: "image" in d),
    "text_only": ("onevision/text_only_train.json", "onevision/images", lambda d: "image" not in d),
    "mixed": ("onevision/mixed_image_text_train.json", "onevision/images", None),
    "eval": ("onevision/eval_chartqa_500.json", "onevision/images", None),
    "multi_image": ("multi_image/mantis_multi_image_train.json", "multi_image/images", None),
    "drivelm": ("drivelm/drivelm_train_multi_image.json", "drivelm", None),
    "video": ("video/video_sft_train.json", "video/videos", None),
    "video_grpo": ("video/video_grpo_mc.json", "video/videos", None),
    "video_dpo": ("video/video_dpo_mc.json", "video/videos", None),
    "dpo": ("mmpr/mmpr_dpo_train.json", "mmpr", None),
    "dpo_reasoning": ("mmpr/mmpr_dpo_reasoning_train.json", "mmpr", None),
    "grpo": ("r1/r1_grpo_train.json", "r1/images", None),
    "sft_reasoning": ("r1/r1_sft_reasoning_train.json", "r1/images", None),
    "cls": ("food101_cls/food101_10cls_train.json", "/data/datasets/food-101", None),
    "cls_eval": ("food101_cls/food101_10cls_test.json", "/data/datasets/food-101", None),
    "eval_mix": ("mix/eval_chartqa_drivelm.json", ".", None),  # tools/build_mix.py 生成，测 eval_generate.py
}
folders = json.load(open(out / "image_folders.json")) if (out / "image_folders.json").is_file() else {}
for name, (src, folder, cond) in SETS.items():
    if args.only and name not in args.only:
        continue
    p = root / src
    if not p.is_file():
        print(f"跳过 {name}：{p} 不存在")
        continue
    rnd = random.Random(name)  # 每份单独定种子，重新生成某一份不影响其他几份
    data = json.load(open(p))
    if cond:
        data = [d for d in data if cond(d)]
    if name == "mixed":  # 保证小样本里图文都有
        img = [d for d in data if "image" in d][: args.n // 2]
        txt = [d for d in data if "image" not in d][: args.n // 2]
        sample = img + txt
        rnd.shuffle(sample)
    elif name == "eval_mix":  # ChartQA、DriveLM 交替排列：分 2 片时一片全是单图，一片全是 6 路相机
        chart = [d for d in data if not d["id"].startswith("drivelm")][: args.n // 2]
        drive = [d for d in data if d["id"].startswith("drivelm")][: args.n // 2]
        sample = [x for pair in zip(chart, drive) for x in pair]
    else:
        sample = rnd.sample(data, min(args.n, len(data)))
    with open(out / f"{name}.json", "w") as f:
        json.dump(sample, f, ensure_ascii=False)
    folders[name] = folder if folder.startswith("/") else str(root / folder)
    print(f"{name}: {len(sample)} 条 -> {out / (name + '.json')}")
with open(out / "image_folders.json", "w") as f:
    json.dump(folders, f, indent=1)
