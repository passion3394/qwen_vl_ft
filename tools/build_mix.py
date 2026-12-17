#!/usr/bin/env python3
"""把几个已转换好的数据集合并成一个训练 JSON。

仓库只接受一个 --image_folder，所以合并时把各数据集的图像 / 视频路径改成相对数据根目录（DATA）的路径，
训练时 --image_folder 填 DATA。默认生成主实验用的两份文件：

    DATA/mix/onevision_drivelm_train.json   OneVision 混合（图像 + 纯文本）抽 N 条 + DriveLM 训练划分（全部）
    DATA/mix/eval_chartqa_drivelm.json      评测：ChartQA 500 条 + DriveLM 留出场景 300 条

    python build_mix.py --data /data/datasets/qwen_vl_ft --onevision 300000
    python build_mix.py --data ... --spec "onevision/mixed_image_text_train.json:onevision/images:50000" \\
                       --spec "multi_image/mantis_multi_image_train.json:multi_image/images" --out mix/my.json
"""
import argparse
import json
import random
from pathlib import Path


def load(data, rel_json, rel_folder, limit, rnd):
    items = json.load(open(Path(data) / rel_json))
    rnd.shuffle(items)
    if limit:
        items = items[:limit]
    out = []
    for it in items:
        it = dict(it)
        for key in ("image", "video"):
            if key in it:
                v = it[key]
                it[key] = [f"{rel_folder}/{x}" for x in v] if isinstance(v, list) else f"{rel_folder}/{v}"
        out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/data/datasets/qwen_vl_ft")
    ap.add_argument("--onevision", type=int, default=300000, help="默认配方里 OneVision 混合数据抽多少条")
    ap.add_argument("--spec", action="append", default=None, help="JSON:图像目录[:条数]，都相对 --data；可重复")
    ap.add_argument("--out", default=None, help="相对 --data 的输出路径")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    data = Path(args.data)
    if args.spec:
        jobs = [(args.out or "mix/custom.json", [s.split(":") for s in args.spec])]
    else:
        jobs = [
            ("mix/onevision_drivelm_train.json",
             [["onevision/mixed_image_text_train.json", "onevision/images", str(args.onevision)],
              ["drivelm/drivelm_train_split.json", "drivelm"]]),
            ("mix/eval_chartqa_drivelm.json",
             [["onevision/eval_chartqa_500.json", "onevision/images"], ["drivelm/drivelm_eval_300.json", "drivelm"]]),
        ]
    for out, specs in jobs:
        merged = []
        for spec in specs:
            rel_json, rel_folder = spec[0], spec[1]
            limit = int(spec[2]) if len(spec) > 2 and spec[2] else 0
            part = load(data, rel_json, rel_folder, limit, rnd)
            print(f"  {rel_json}: {len(part)} 条")
            merged += part
        rnd.shuffle(merged)
        p = data / out
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(merged, f, ensure_ascii=False)
        print(f"{p}: {len(merged)} 条（训练时 --image_folder {data}）")


if __name__ == "__main__":
    main()
