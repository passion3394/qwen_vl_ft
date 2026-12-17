#!/usr/bin/env python3
"""训练后的生成式评测：读 LLaVA 格式的评测 JSON（单轮，gpt 回答作参考答案），用 HF generate 贪心解码，算指标。

训练中的生成式评测（train_sft_eval.py）在 ZeRO-3 下每生成一个 token 都要把整个模型的权重收集一遍，
9B 以上很慢；训练结束后用这个脚本，每张卡（或每两张卡）放一份完整模型并行评测更快。
LoRA 结果要先用 src/merge_lora_weights.py 合并。

    # 8 张卡各放一份 9B，切 8 片并行，最后合并
    for i in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$i python eval_generate.py --model OUT/merged --data eval.json --image-folder DATA \\
          --num-shards 8 --shard $i --out OUT/eval &
    done; wait
    python eval_generate.py --merge OUT/eval
    # 27B（bf16 约 56 GB）每份占两张卡：CUDA_VISIBLE_DEVICES=0,1 ... --device-map auto --num-shards 4 --shard 0

提示的拼法、图像分辨率要和训练一致：--min-pixels / --max-pixels 对应训练的 --image_min_pixels / --image_max_pixels，
训练时加了 --preserve_media_token_whitespace True 的（DriveLM、build_mix.py 生成的混合集）评测时加
--preserve-media-token-whitespace。

指标（按 data_source 分组，再给总体）：exact_match（规范化后完全相同）、contains（参考答案出现在输出里）、
token_f1（词袋 F1，适合 DriveLM 这类句子答案）。
"""
import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def norm(s):
    s = (s or "").split("</think>")[-1]
    s = re.sub(r"</?answer>", " ", s)
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation.replace("%", "").replace(".", "")))
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)  # 去掉句点，保留小数点
    return re.sub(r"\s+", " ", s).strip()


def token_f1(pred, ref):
    p, r = norm(pred).split(), norm(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def group_of(sample):
    return sample.get("data_source") or sample["id"].split("_")[0].split("/")[0]


def score(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
        groups["ALL"].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        n = len(rs)
        out[g] = {"n": n,
                  "exact_match": sum(norm(r["pred"]) == norm(r["ref"]) for r in rs) / n,
                  "contains": sum(norm(r["ref"]) in norm(r["pred"]) for r in rs) / n,
                  "token_f1": sum(token_f1(r["pred"], r["ref"]) for r in rs) / n}
    return out


VISION_TOKENS = "<|vision_start|><|image_pad|><|vision_end|>"


def build_prompt(sample, image_folder, preserve_whitespace):
    """和仓库训练时一样拼用户提示（src/dataset/data_utils.py 的 replace_image_tokens）：

    默认把 <image> 连同前后的换行一起换成视觉 token；--preserve-media-token-whitespace 时只换 <image> 本身，
    训练时加了 --preserve_media_token_whitespace True（例如 DriveLM）的模型，评测时也要加。
    """
    human = sample["conversations"][0]["value"]
    imgs = sample.get("image") or []
    if isinstance(imgs, str):
        imgs = [imgs]
    if human.count("<image>") != len(imgs):
        raise ValueError(f"{sample['id']}: <image> 占位符 {human.count('<image>')} 个，图像 {len(imgs)} 张")
    if preserve_whitespace:
        content = human.replace("<image>", VISION_TOKENS)
    else:
        content = re.sub(r"\n*<image>\n*", VISION_TOKENS, human)
    paths = [p if os.path.isabs(p) else os.path.join(image_folder, p) for p in imgs]
    return content, paths


def run(args):
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    data = json.load(open(args.data))
    data = data[args.shard::args.num_shards][: args.limit or None]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"pred_{args.shard:02d}-of-{args.num_shards:02d}.jsonl"
    done = set()
    if pred_path.is_file():  # 断点续跑
        done = {json.loads(l)["id"] for l in open(pred_path)}
    cfg = AutoConfig.from_pretrained(args.model)
    vcfg = getattr(cfg, "vision_config", None)
    patch = getattr(vcfg, "patch_size", 14) if vcfg is not None else 14
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device_map or {"": 0},
        attn_implementation=args.attn_implementation)
    model.eval()
    t0, n = time.time(), 0
    with open(pred_path, "a") as fo:
        for s in data:
            if s["id"] in done:
                continue
            content, paths = build_prompt(s, args.image_folder, args.preserve_media_token_whitespace)
            # 内容是字符串时聊天模板原样放进去；Qwen3.5 关思考时助手开头是 <think>\n\n</think>\n\n，和训练一致
            text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=args.thinking)
            images = None
            if paths:
                items = [{"type": "image", "image": p, "min_pixels": args.min_pixels, "max_pixels": args.max_pixels}
                         for p in paths]
                images, _ = process_vision_info([{"role": "user", "content": items}], image_patch_size=patch)
            if n == 0 and not done:
                print(f"[shard {args.shard}] 第一条的提示：{text[:600]!r}", flush=True)
            inputs = processor(text=[text], images=images, return_tensors="pt", do_resize=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            pred = processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            ref = s["conversations"][1]["value"]
            fo.write(json.dumps({"id": s["id"], "group": group_of(s), "pred": pred, "ref": ref},
                                ensure_ascii=False) + "\n")
            fo.flush()
            n += 1
            if n % 20 == 0:
                print(f"[shard {args.shard}] {n}/{len(data) - len(done)}，{(time.time() - t0) / n:.2f} s/条", flush=True)
    print(f"[shard {args.shard}] 完成 {n} 条，{time.time() - t0:.0f} s -> {pred_path}")


def merge(out_dir):
    rows = []
    for p in sorted(Path(out_dir).glob("pred_*.jsonl")):
        rows += [json.loads(l) for l in open(p)]
    if not rows:
        raise SystemExit(f"{out_dir} 下没有 pred_*.jsonl")
    res = score(rows)
    with open(Path(out_dir) / "metrics.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"{'group':40s} {'n':>5s} {'exact':>7s} {'contains':>9s} {'tokenF1':>8s}")
    for g, m in res.items():
        print(f"{g:40s} {m['n']:5d} {m['exact_match']:7.3f} {m['contains']:9.3f} {m['token_f1']:8.3f}")
    print(f"已写入 {Path(out_dir) / 'metrics.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="模型目录（全参输出目录或合并后的 LoRA）")
    ap.add_argument("--data", help="评测 JSON（LLaVA 格式，单轮）")
    ap.add_argument("--image-folder", default="")
    ap.add_argument("--out", help="输出目录")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="每个分片最多评测多少条（0 不限）")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--min-pixels", type=int, default=256 * 32 * 32, help="和训练的 --image_min_pixels 一致")
    ap.add_argument("--max-pixels", type=int, default=1024 * 32 * 32, help="和训练的 --image_max_pixels 一致")
    ap.add_argument("--preserve-media-token-whitespace", action="store_true",
                    help="训练时用了 --preserve_media_token_whitespace True 就加上")
    ap.add_argument("--device-map", default=None, help="模型放不下一张卡时用 auto")
    ap.add_argument("--thinking", action="store_true", help="Qwen3.5 打开思考模式（默认关闭）")
    ap.add_argument("--attn-implementation", default="sdpa", help="Qwen3.5 用 sdpa；Qwen3-VL 可以用 flash_attention_2")
    ap.add_argument("--merge", metavar="OUT_DIR", help="合并各分片的预测并算指标")
    args = ap.parse_args()
    if args.merge:
        merge(args.merge)
        return
    if not (args.model and args.data and args.out):
        sys.exit("需要 --model --data --out（或 --merge）")
    run(args)


if __name__ == "__main__":
    main()
