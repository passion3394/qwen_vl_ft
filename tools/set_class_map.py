#!/usr/bin/env python3
"""把分类任务的类别映射写进仓库的 src/dataset/cls_dataset.py。

仓库要求手工修改 cls_dataset.py 里的 CLASS_2_ID（README「Classification Finetuning」），这个脚本按 JSON 文件替换它，
第一次修改时把原文件备份成 cls_dataset.py.orig。训练时 --num_labels 要等于类别数。

    python set_class_map.py --class-map /data/datasets/qwen_vl_ft/food101_cls/class_2_id.json
    python set_class_map.py --restore            # 恢复原文件
"""
import argparse
import json
import re
import shutil
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", default="/workspace/Qwen-VL-Series-Finetune")
ap.add_argument("--class-map", help="JSON：{类别名: 编号}，编号从 0 开始连续")
ap.add_argument("--user-message", default=None, help="数据里没有 prompt 字段时使用的提示词")
ap.add_argument("--restore", action="store_true")
args = ap.parse_args()

path = Path(args.repo) / "src" / "dataset" / "cls_dataset.py"
orig = path.with_name(path.name + ".orig")
if args.restore:
    if orig.is_file():
        shutil.copy(orig, path)
        print(f"已恢复 {path}")
    raise SystemExit(0)
if not args.class_map:
    raise SystemExit("需要 --class-map")
mapping = json.load(open(args.class_map))
ids = sorted(mapping.values())
if ids != list(range(len(ids))):
    raise SystemExit("类别编号必须是从 0 开始的连续整数")
if not orig.is_file():
    shutil.copy(path, orig)
src = path.read_text()
new_map = "CLASS_2_ID = " + json.dumps(mapping, indent=4, ensure_ascii=False) + "\n"
src, n = re.subn(r"^CLASS_2_ID\s*=\s*\{.*?^\}[ \t]*\n", lambda _: new_map, src, count=1, flags=re.S | re.M)
if n != 1:
    raise SystemExit(f"{path} 里没找到 CLASS_2_ID 的定义")
if args.user_message is not None:
    msg = 'USER_MESSAGE = """' + args.user_message.replace('"""', "'''") + '"""\n'
    src, n = re.subn(r'^USER_MESSAGE\s*=\s*""".*?"""[ \t]*\n', lambda _: msg, src, count=1, flags=re.S | re.M)
    if n != 1:
        raise SystemExit(f"{path} 里没找到 USER_MESSAGE 的定义")
path.write_text(src)
print(f"已写入 {len(mapping)} 个类别到 {path}；训练时设置 --num_labels {len(mapping)}")
