#!/usr/bin/env python3
"""下载并转换 Qwen-VL-Series-Finetune 各类训练数据，输出仓库要求的 LLaVA 格式 JSON 和图像 / 视频文件。

用法：
    python prepare_datasets.py --root /data/datasets/qwen_vl_ft                 # 全部
    python prepare_datasets.py --root /data/datasets/qwen_vl_ft --only r1 food101_cls

每个数据集完成后写 <root>/<名字>/DONE.json（样本数、输出文件、训练时 --image_folder 该填什么）。
已完成的数据集再次运行会跳过（--force 重做）。原始压缩包 / parquet 下载到 <root>/_raw/，转换成功后删除，
只保留转换结果，以节省磁盘。

数据集与仓库 README「Dataset Preparation」中格式的对应：
    onevision    单图 SFT、纯文本（混合模态）、生成式评测集      lmms-lab/LLaVA-OneVision-Data 的子集
    mantis       多图 SFT（通用）                               TIGER-Lab/Mantis-Instruct 的子集
    drivelm      多图 SFT（驾驶，6 路相机）                     DriveLM-nuScenes v1.1（官方 Google Drive）
    video        视频 SFT，以及由选择题构造的视频 GRPO / DPO     lmms-lab/LLaVA-Video-178K 的子集
    mmpr         DPO（普通）与带推理的 DPO                      OpenGVLab/MMPR v1.0
    r1           GRPO 与带推理的 SFT                            lmms-lab/multimodal-open-r1-8k-verified
    food101_cls  分类                                           本机已有的 Food-101
"""
import argparse
import datetime
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- 选用的子集
ONEVISION_IMAGE_CONFIGS = [
    # 通用描述 / 问答（GPT-4V / 4o 标注）
    "sharegpt4v(coco)", "sharegpt4v(llava)", "sharegpt4o", "allava_instruct_laion4v", "allava_instruct_vflan4v",
    "llava_wild_4v_39k_filtered", "llava_wild_4v_12k_filtered", "image_textualization(filtered)", "lrv_normal(filtered)",
    # OCR、文档、图表
    "chartqa(cauldron,llava_format)", "textcaps", "textocr(gpt4v)", "ai2d(gpt4v)", "infographic_vqa",
    "llavar_gpt4_20k", "chart2text(cauldron)",
    # 数学、科学
    "geo170k(qa)", "geo170k(align)", "mavis_math_metagen", "scienceqa(nona_context)", "MathV360K_TQA",
    "tqa(cauldron,llava_format)",
]
ONEVISION_TEXT_CONFIGS = ["magpie_pro(l3_80b_st)", "Evol-Instruct-GPT4-Turbo"]
ONEVISION_EVAL_CONFIG, ONEVISION_EVAL_N = "chartqa(cauldron,llava_format)", 500
ONEVISION_MIXED = (450_000, 50_000)  # 混合模态训练集：图像样本数、纯文本样本数

MANTIS_SUBSETS = ["birds-to-words", "spot-the-diff", "multi_vqa", "lrv_multi", "iconqa"]

VIDEO_SUBSETS = ["0_30_s_nextqa", "30_60_s_nextqa", "0_30_s_activitynetqa", "30_60_s_activitynetqa"]

# DriveLM 官方文档（docs/data_prep_nus.md、challenge/README.md）给出的 Google Drive 文件
DRIVELM_GDRIVE = {
    "v1_1_train_nus.json": "1CvTPwChKvfnvrZ1Wr0ZNVqtibkkNeGgt",
    "v1_1_val_nus_q_only.json": "1fsVP7jOpvChcpoXVdypaZ4HREX1gA7As",
    "drivelm_nus_imgs_train.zip": "1DeosPGYeM2gXSChjMODGsQChZyYDmaUz",
    "drivelm_nus_imgs_val.zip": "18f8ygNxGZWat-crUjroYuQbd39Sk9xCo",
}
DRIVELM_CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
DRIVELM_QA_PER_SAMPLE = 10

MMPR_REASONING_MAX = 60_000
MMPR_PLAIN_MAX = 200_000

FOOD101_ROOT = Path(os.environ.get("FOOD101", "/data/datasets/food-101"))  # 要求下面已有 train/、test/、classes.txt
FOOD101_SMALL_CLASSES = 10

MARGIN_GB = 30  # 任何时候 /data 至少留这么多空间
IMG_TOKEN, VID_TOKEN = "<image>", "<video>"


# ---------------------------------------------------------------- 通用工具
def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def need_space(root, gb, what):
    f = free_gb(root)
    if f - gb < MARGIN_GB:
        raise SystemExit(f"[存储不够] {what} 需要约 {gb:.0f} GB，{root} 只剩 {f:.0f} GB（还要保留 {MARGIN_GB} GB 余量）")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def safe_name(s):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", s).strip("_")


def img_ext(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    if b[:2] == b"BM":
        return ".bmp"
    if b[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    return ".jpg"


def _snapshot(repo, patterns, dest):
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=patterns, local_dir=dest, max_workers=8)


def _bytes_on_disk(d):
    total = 0
    for dirpath, _, files in os.walk(d):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_blocks * 512
            except OSError:
                pass
    return total


def hf_download(repo, patterns, dest, xet=True, stall_minutes=8, retries=8):
    """snapshot_download 放在子进程里跑，带停滞检测：dest 下的实际写入量 stall_minutes 分钟不增长就杀掉重试。

    xet=True 用 Xet 存储协议（多数文件更快，但偶尔会卡在最后一段不动；文件是预分配的稀疏文件，不能断点续传，
    重试前删掉半成品）；xet=False 用普通 HTTP（约 7 MB/s，支持断点续传，适合单个十几 GB 的大文件）。
    """
    import multiprocessing as mp

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    env_backup = os.environ.get("HF_HUB_DISABLE_XET")
    if not xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    # 打开 Xet 分块缓存（默认很小）：卡住重试时已下载的分块直接从缓存取，只需重新下载卡住的那一段。
    # 缓存在 ~/.cache/huggingface/xet，全部数据准备完后可以删掉。
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", str(40 * 10**9))
    try:
        for attempt in range(1, retries + 1):
            log(f"下载 {repo} {patterns} -> {dest}（{'xet' if xet else 'http'}，第 {attempt} 次）")
            p = mp.get_context("spawn").Process(target=_snapshot, args=(repo, patterns, str(dest)))
            p.start()
            last, last_t = -1, time.time()
            stalled = False
            while p.is_alive():
                p.join(30)
                used = _bytes_on_disk(dest)
                if used != last:
                    last, last_t = used, time.time()
                elif time.time() - last_t > stall_minutes * 60:
                    stalled = True
                    log(f"{stall_minutes} 分钟没有写入新数据，结束下载进程后重试")
                    p.kill()
                    p.join()
                    break
            if not stalled and p.exitcode == 0:
                return dest
            if not stalled:
                log(f"下载进程退出码 {p.exitcode}，稍后重试")
                time.sleep(30)
            if xet:  # Xet 的半成品是预分配的稀疏文件，必须删掉
                for f in dest.glob(".cache/huggingface/download/**/*.incomplete"):
                    f.unlink()
        raise SystemExit(f"{repo} 下载 {retries} 次都没有成功")
    finally:
        if env_backup is None:
            os.environ.pop("HF_HUB_DISABLE_XET", None)
        else:
            os.environ["HF_HUB_DISABLE_XET"] = env_backup


def gdrive_download(file_id, dest):
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"下载 Google Drive {file_id} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run([sys.executable, "-m", "gdown", file_id, "-O", str(tmp)], check=True)
    os.replace(tmp, dest)
    return dest


def clean_conversations(convs, n_media, token):
    """整理成 human / gpt 交替、以 human 开头的多轮对话，并保证媒体占位符数量正确。不合格返回 None。

    n_media=0（纯文本）时去掉所有占位符；占位符一个都没有时在第一轮前面补齐；数量对不上的样本丢弃。
    """
    turns = []
    for c in convs:
        frm = {"user": "human", "assistant": "gpt"}.get(c.get("from") or c.get("role"), c.get("from") or c.get("role"))
        val = c.get("value") if "value" in c else c.get("content")
        if frm not in ("human", "gpt") or not isinstance(val, str):
            continue
        if turns and turns[-1]["from"] == frm:  # 连续两轮同一角色：拼起来
            turns[-1]["value"] += "\n" + val
        else:
            turns.append({"from": frm, "value": val})
    while turns and turns[0]["from"] != "human":
        turns.pop(0)
    if turns and turns[-1]["from"] == "human":
        turns.pop()
    if len(turns) < 2 or any(not t["value"].strip() for t in turns if t["from"] == "gpt"):
        return None
    other = VID_TOKEN if token == IMG_TOKEN else IMG_TOKEN
    for t in turns:
        t["value"] = t["value"].replace(other, "")  # LLaVA-Video 用 <image> 表示视频，统一换成目标占位符前先清掉
    n_tok = sum(t["value"].count(token) for t in turns if t["from"] == "human")
    n_tok_gpt = sum(t["value"].count(token) for t in turns if t["from"] == "gpt")
    if n_tok_gpt:
        return None
    if n_media == 0:
        for t in turns:
            t["value"] = t["value"].replace(token, "").strip()
        return turns
    if n_tok == 0:
        turns[0]["value"] = (token + "\n") * n_media + turns[0]["value"].lstrip()
    elif n_tok != n_media:
        return None
    return turns


def done_path(root, name):
    if name == "drivelm_split":
        return Path(root) / "drivelm" / "DONE_split.json"
    return Path(root) / name / "DONE.json"


def finish(root, name, info):
    info = {"dataset": name, "finished": datetime.datetime.now().isoformat(timespec="seconds"), **info}
    write_json(done_path(root, name), info)
    info.pop("finished")
    log(f"{name} 完成：{json.dumps(info, ensure_ascii=False)[:600]}")


def extract_zip(zpath, dest):
    log(f"解压 {zpath} -> {dest}")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)


def extract_tar(tpath, dest):
    log(f"解压 {tpath} -> {dest}")
    Path(dest).mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "xzf", str(tpath), "-C", str(dest)], check=True)


# ---------------------------------------------------------------- LLaVA-OneVision（单图、纯文本、评测集）
def onevision(root):
    import pyarrow.parquet as pq

    out = Path(root) / "onevision"
    raw = Path(root) / "_raw" / "onevision"
    (out / "jsons").mkdir(parents=True, exist_ok=True)
    counts = {}
    for cfg in ONEVISION_IMAGE_CONFIGS + ONEVISION_TEXT_CONFIGS:
        sname = safe_name(cfg)
        jpath = out / "jsons" / f"{sname}.json"
        if jpath.is_file():
            counts[cfg] = len(json.load(open(jpath)))
            continue
        need_space(root, 15, f"OneVision {cfg}")
        # 单个 parquet 只有几百 MB，用普通 HTTP（可断点续传），避免 Xet 卡在最后一段
        d = hf_download("lmms-lab/LLaVA-OneVision-Data", [f"{cfg}/*.parquet"], raw, xet=False)
        files = sorted((d / cfg).glob("*.parquet"))
        if not files:
            raise SystemExit(f"OneVision {cfg} 没有下载到 parquet")
        img_dir = out / "images" / sname
        img_dir.mkdir(parents=True, exist_ok=True)
        entries, n, bad = [], 0, 0
        for fpath in files:
            pf = pq.ParquetFile(fpath)
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg).to_pylist():
                    img = row.get("image")
                    has_img = isinstance(img, dict) and img.get("bytes")
                    convs = clean_conversations(row["conversations"], 1 if has_img else 0, IMG_TOKEN)
                    if convs is None:
                        bad += 1
                        continue
                    e = {"id": str(row.get("id") or f"{sname}_{n}"), "conversations": convs, "data_source": cfg}
                    if has_img:
                        b = img["bytes"]
                        rel = f"{sname}/{n:07d}{img_ext(b)}"
                        with open(out / "images" / rel, "wb") as f:
                            f.write(b)
                        e = {"id": e["id"], "image": rel, "conversations": convs, "data_source": cfg}
                    entries.append(e)
                    n += 1
        write_json(jpath, entries)
        counts[cfg] = len(entries)
        log(f"OneVision {cfg}: {len(entries)} 条（丢弃 {bad} 条格式不合格）")
        shutil.rmtree(d / cfg, ignore_errors=True)
        if not any(img_dir.iterdir()):
            img_dir.rmdir()

    # 合并：评测集从 chartqa 里留出 500 条，不进训练集
    rnd = random.Random(0)
    image_all, text_all, eval_set = [], [], []
    for cfg in ONEVISION_IMAGE_CONFIGS:
        data = json.load(open(out / "jsons" / f"{safe_name(cfg)}.json"))
        if cfg == ONEVISION_EVAL_CONFIG:
            rnd.shuffle(data)
            # 评测用单轮、短答案的样本，方便算精确匹配
            single = [d for d in data if len(d["conversations"]) == 2 and len(d["conversations"][1]["value"]) <= 40]
            eval_set = single[:ONEVISION_EVAL_N]
            held = {id(d) for d in eval_set}
            data = [d for d in data if id(d) not in held]
        image_all += data
    for cfg in ONEVISION_TEXT_CONFIGS:
        text_all += json.load(open(out / "jsons" / f"{safe_name(cfg)}.json"))
    rnd.shuffle(image_all)
    rnd.shuffle(text_all)
    n_img, n_txt = min(ONEVISION_MIXED[0], len(image_all)), min(ONEVISION_MIXED[1], len(text_all))
    mixed = image_all[:n_img] + text_all[:n_txt]
    rnd.shuffle(mixed)
    write_json(out / "single_image_train.json", image_all)
    write_json(out / "text_only_train.json", text_all)
    write_json(out / "mixed_image_text_train.json", mixed)
    write_json(out / "eval_chartqa_500.json", eval_set)
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "onevision", {
        "image_folder": str(out / "images"),
        "files": {"single_image_train.json": len(image_all), "text_only_train.json": len(text_all),
                  "mixed_image_text_train.json": len(mixed), "eval_chartqa_500.json": len(eval_set)},
        "per_config": counts})


# ---------------------------------------------------------------- Mantis-Instruct（通用多图）
def mantis(root):
    import pyarrow.parquet as pq

    out = Path(root) / "multi_image"
    raw = Path(root) / "_raw" / "mantis"
    counts, merged = {}, []
    for sub in MANTIS_SUBSETS:
        jpath = out / "jsons" / f"mantis_{safe_name(sub)}.json"
        if jpath.is_file():
            data = json.load(open(jpath))
        else:
            need_space(root, 10, f"Mantis {sub}")
            d = hf_download("TIGER-Lab/Mantis-Instruct", [f"{sub}/*"], raw)
            img_root = out / "images" / safe_name(sub)
            for z in sorted((d / sub).glob("*.zip")):
                extract_zip(z, img_root)
            # 标注里的路径可能是 zip 内的相对路径，也可能只有文件名
            index = {}
            for p in img_root.rglob("*"):
                if p.is_file():
                    rel = p.relative_to(out / "images").as_posix()
                    index.setdefault(p.name, rel)
                    index[p.relative_to(img_root).as_posix()] = rel
            data, bad = [], 0
            for f in sorted((d / sub).glob("train*.parquet")):
                for row in pq.read_table(f).to_pylist():
                    paths = [index.get(x["path"]) or index.get(Path(x["path"]).name) for x in row["images"]]
                    if not paths or any(p is None for p in paths):
                        bad += 1
                        continue
                    convs = clean_conversations(row["conversation"], len(paths), IMG_TOKEN)
                    if convs is None:
                        bad += 1
                        continue
                    data.append({"id": f"mantis_{sub}_{row['id']}", "image": paths, "conversations": convs,
                                 "data_source": f"mantis/{sub}"})
            write_json(jpath, data)
            log(f"Mantis {sub}: {len(data)} 条（丢弃 {bad} 条）")
            shutil.rmtree(d / sub, ignore_errors=True)
        counts[sub] = len(data)
        merged += data
    random.Random(0).shuffle(merged)
    write_json(out / "mantis_multi_image_train.json", merged)
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "multi_image", {"image_folder": str(out / "images"),
                                 "files": {"mantis_multi_image_train.json": len(merged)}, "per_subset": counts})


# ---------------------------------------------------------------- DriveLM-nuScenes（驾驶多图）
def drivelm(root):
    out = Path(root) / "drivelm"
    raw = Path(root) / "_raw" / "drivelm"
    need_space(root, 10, "DriveLM")
    files = {k: gdrive_download(v, raw / k) for k, v in DRIVELM_GDRIVE.items()}
    for k in ("drivelm_nus_imgs_train.zip", "drivelm_nus_imgs_val.zip"):
        extract_zip(files[k], out)
    # 官方路径是 ../nuscenes/samples/CAM_xx/xxx.jpg，解压后在 <out> 下找 samples 目录
    cands = [p for p in out.rglob("samples") if p.is_dir() and (p / "CAM_FRONT").is_dir()]
    if not cands:
        raise SystemExit(f"{out} 下没有找到 samples/CAM_FRONT，压缩包结构与预期不同")
    samples_rel = cands[0].relative_to(out).as_posix()  # 例如 nuscenes/samples

    def img_rel(p):
        tail = p.split("samples/", 1)[1]
        return f"{samples_rel}/{tail}"

    def header(paths):
        return "".join(f"{cam}: {IMG_TOKEN}\n" for cam in DRIVELM_CAMS if cam in paths)

    train = json.load(open(files["v1_1_train_nus.json"]))
    samples, missing, qa_total = [], 0, 0
    for scene_tok, scene in train.items():
        for kf_tok, kf in scene["key_frames"].items():
            paths = kf["image_paths"]
            imgs = [img_rel(paths[c]) for c in DRIVELM_CAMS if c in paths]
            if not all((out / p).is_file() for p in imgs):
                missing += 1
                continue
            qas = [qa for t in ("perception", "prediction", "planning", "behavior") for qa in kf["QA"].get(t, [])
                   if qa.get("Q") and qa.get("A")]
            qa_total += len(qas)
            for ci in range(0, len(qas), DRIVELM_QA_PER_SAMPLE):
                chunk = qas[ci:ci + DRIVELM_QA_PER_SAMPLE]
                convs = []
                for j, qa in enumerate(chunk):
                    q = qa["Q"].strip()
                    convs.append({"from": "human", "value": (header(paths) + q) if j == 0 else q})
                    convs.append({"from": "gpt", "value": qa["A"].strip()})
                samples.append({"id": f"drivelm_{kf_tok}_{ci // DRIVELM_QA_PER_SAMPLE}", "image": imgs,
                                "conversations": convs, "data_source": "drivelm_nus_v1_1"})
    write_json(out / "drivelm_train_multi_image.json", samples)
    # 验证集只有问题没有答案，按“每个问题一条”保存，供推理 / 提交挑战赛使用
    val = json.load(open(files["v1_1_val_nus_q_only.json"]))
    val_items = []
    for scene_tok, scene in val.items():
        for kf_tok, kf in scene["key_frames"].items():
            paths = kf["image_paths"]
            imgs = [img_rel(paths[c]) for c in DRIVELM_CAMS if c in paths]
            for t, qas in kf["QA"].items():
                for k, qa in enumerate(qas):
                    val_items.append({"id": f"{scene_tok}_{kf_tok}_{t}_{k}", "image": imgs,
                                      "question": header(paths) + qa["Q"].strip(), "tag": qa.get("tag")})
    write_json(out / "drivelm_val_questions.json", val_items)
    shutil.copy(files["v1_1_train_nus.json"], out / "v1_1_train_nus.json")
    shutil.copy(files["v1_1_val_nus_q_only.json"], out / "v1_1_val_nus_q_only.json")
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "drivelm", {"image_folder": str(out), "files": {
        "drivelm_train_multi_image.json": len(samples), "drivelm_val_questions.json": len(val_items)},
        "keyframes_missing_images": missing, "qa_pairs": qa_total, "qa_per_sample": DRIVELM_QA_PER_SAMPLE})


# ---------------------------------------------------------------- LLaVA-Video-178K（视频 SFT / GRPO / DPO）
_OPT = re.compile(r"^\s*([A-H])\.\s*(.+?)\s*$")


def video(root):
    out = Path(root) / "video"
    raw = Path(root) / "_raw" / "video"
    vids = out / "videos"
    sft, grpo, dpo, counts = [], [], [], Counter()
    rnd = random.Random(0)
    for sub in VIDEO_SUBSETS:
        jdone = out / "jsons" / f"{sub}.json"
        if jdone.is_file():
            part = json.load(open(jdone))
        else:
            need_space(root, 15, f"视频 {sub}")
            d = hf_download("lmms-lab/LLaVA-Video-178K", [f"{sub}/*"], raw)
            for t in sorted((d / sub).glob("*.tar.gz")):
                extract_tar(t, vids)
                t.unlink()
            part = {"oe": [], "mc": []}
            for j in sorted((d / sub).glob("*_qa_processed.json")):
                kind = "mc" if "_mc_" in j.name else "oe"
                for row in json.load(open(j)):
                    if not (vids / row["video"]).is_file():
                        counts["missing_video"] += 1
                        continue
                    convs = clean_conversations(row["conversations"], 1, VID_TOKEN)
                    if convs is None:
                        counts["bad"] += 1
                        continue
                    part[kind].append({"id": f"{sub}_{row['id']}", "video": row["video"], "conversations": convs,
                                       "data_source": sub})
            write_json(jdone, part)
            shutil.rmtree(d / sub, ignore_errors=True)
        sft += part["oe"] + part["mc"]
        counts[f"{sub}_oe"] = len(part["oe"])
        counts[f"{sub}_mc"] = len(part["mc"])
        # 选择题 -> GRPO（参考答案是选项字母）与 DPO（正确选项 vs 随机错误选项）
        for s in part["mc"]:
            if len(s["conversations"]) != 2:
                continue
            q, a = s["conversations"][0]["value"], s["conversations"][1]["value"].strip()
            opts = [m.groups() for m in map(_OPT.match, q.splitlines()) if m]
            m = re.match(r"^\s*\(?([A-H])\)?[.:)]", a + ".")
            if len(opts) < 2 or not m:
                continue
            gold = m.group(1)
            stem = q.split("Please provide your answer", 1)[0].rstrip()
            grpo.append({"id": s["id"], "video": s["video"], "conversations": [
                {"from": "human", "value": stem + "\nAnswer with the option's letter inside <answer></answer>."},
                {"from": "gpt", "value": f"<answer>{gold}</answer>"}]})
            wrong = [f"{k}. {v}" for k, v in opts if k != gold]
            dpo.append({"id": s["id"], "video": s["video"], "prompt": q, "chosen": a, "rejected": rnd.choice(wrong)})
    rnd.shuffle(sft)
    write_json(out / "video_sft_train.json", sft)
    write_json(out / "video_grpo_mc.json", grpo)
    write_json(out / "video_dpo_mc.json", dpo)
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "video", {"image_folder": str(vids), "files": {
        "video_sft_train.json": len(sft), "video_grpo_mc.json": len(grpo), "video_dpo_mc.json": len(dpo)},
        "counts": dict(counts)})


# ---------------------------------------------------------------- MMPR v1.0（DPO / 带推理的 DPO）
_ANS = re.compile(r"(?is)^(.*\S)\s*\n+\s*((?:final answer|answer)\s*[:：].{1,200}?)\s*$")


def split_reasoning(text):
    """把以“Answer: xxx”结尾的 CoT 回答拆成（推理，最终答案）。拆不开返回 None。"""
    m = _ANS.match(text.strip())
    if not m or len(m.group(1)) < 20:
        return None
    return m.group(1).strip(), m.group(2).strip()


def mmpr(root):
    out = Path(root) / "mmpr"
    raw = Path(root) / "_raw" / "mmpr"
    need_space(root, 35, "MMPR")
    d = hf_download("OpenGVLab/MMPR", ["annotations.zip", "images.zip", "meta.json"], raw)
    if not (out / "MMPR" / "images").is_dir():
        extract_zip(d / "images.zip", out)
        (d / "images.zip").unlink()
        # meta.json 里的路径以 MMPR/images/ 开头；压缩包里如果没有顶层 MMPR/ 目录就挪一下
        if not (out / "MMPR" / "images").is_dir() and (out / "images").is_dir():
            (out / "MMPR").mkdir(exist_ok=True)
            shutil.move(str(out / "images"), str(out / "MMPR" / "images"))
    if not (out / "MMPR" / "images").is_dir():
        raise SystemExit(f"{out} 下没有 MMPR/images，images.zip 的结构与预期不同")
    extract_zip(d / "annotations.zip", raw / "ann")
    meta = json.load(open(d / "meta.json"))
    plain, reasoning, stats = [], [], {}
    rnd = random.Random(0)
    for name, m in meta.items():
        ann = raw / "ann" / "annotations" / Path(m["annotation"]).name
        if not ann.is_file():
            stats[name] = "annotation missing"
            continue
        img_root = Path(m["root"])  # 例如 MMPR/images/RLAIF-V
        n_ok = n_r = 0
        with open(ann) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(r.get("image"), str) or not r.get("chosen") or not r.get("rejected"):
                    continue
                rel = (img_root / r["image"]).as_posix()
                if not (out / rel).is_file():
                    continue
                q = r["question"].replace(IMG_TOKEN, "").strip()
                item = {"id": f"mmpr_{safe_name(name)}_{n_ok}", "image": rel, "prompt": f"{IMG_TOKEN}\n{q}",
                        "chosen": r["chosen"].strip(), "rejected": r["rejected"].strip(), "data_source": name}
                plain.append(item)
                n_ok += 1
                c, j = split_reasoning(r["chosen"]), split_reasoning(r["rejected"])
                if c and j and c[1] != j[1]:
                    reasoning.append({**item, "chosen_reasoning": c[0], "chosen": c[1],
                                      "rejected_reasoning": j[0], "rejected": j[1]})
                    n_r += 1
        stats[name] = {"pairs": n_ok, "with_reasoning": n_r}
    rnd.shuffle(plain)
    rnd.shuffle(reasoning)
    rlaif = [x for x in plain if "RLAIF-V" in x["data_source"]]
    write_json(out / "mmpr_dpo_train.json", plain[:MMPR_PLAIN_MAX])
    write_json(out / "rlaif_v_dpo_train.json", rlaif)
    write_json(out / "mmpr_dpo_reasoning_train.json", reasoning[:MMPR_REASONING_MAX])
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "mmpr", {"image_folder": str(out), "files": {
        "mmpr_dpo_train.json": min(len(plain), MMPR_PLAIN_MAX), "rlaif_v_dpo_train.json": len(rlaif),
        "mmpr_dpo_reasoning_train.json": min(len(reasoning), MMPR_REASONING_MAX)},
        "all_pairs": len(plain), "all_reasoning_pairs": len(reasoning), "per_source": stats})


# ---------------------------------------------------------------- multimodal-open-r1-8k（GRPO / 带推理的 SFT）
_THINK = re.compile(r"(?s)<think>(.*?)</think>\s*<answer>(.*?)</answer>")


def r1(root):
    import pyarrow.parquet as pq

    out = Path(root) / "r1"
    raw = Path(root) / "_raw" / "r1"
    d = hf_download("lmms-lab/multimodal-open-r1-8k-verified", ["*.parquet"], raw)
    (out / "images").mkdir(parents=True, exist_ok=True)
    grpo, sft, bad = [], [], 0
    for f in sorted(d.rglob("*.parquet")):
        for row in pq.read_table(f).to_pylist():
            m = _THINK.search(row["solution"] or "")
            b = (row.get("image") or {}).get("bytes")
            if not m or not b:
                bad += 1
                continue
            n = len(grpo)
            rel = f"{n:05d}{img_ext(b)}"
            with open(out / "images" / rel, "wb") as fo:
                fo.write(b)
            reasoning, answer = m.group(1).strip(), m.group(2).strip()
            q = f"{IMG_TOKEN}\n{row['problem'].strip()}\nPut the final answer inside <answer></answer>."
            convs = [{"from": "human", "value": q},
                     {"from": "gpt", "reasoning": reasoning, "value": f"<answer>{answer}</answer>"}]
            grpo.append({"id": f"r1_{n}", "image": rel, "conversations": convs})
            sft.append({"id": f"r1_{n}", "image": rel, "conversations": convs})
    write_json(out / "r1_grpo_train.json", grpo)
    write_json(out / "r1_sft_reasoning_train.json", sft)
    shutil.rmtree(raw, ignore_errors=True)
    finish(root, "r1", {"image_folder": str(out / "images"), "files": {
        "r1_grpo_train.json": len(grpo), "r1_sft_reasoning_train.json": len(sft)}, "skipped": bad})


# ---------------------------------------------------------------- Food-101（分类）
def food101_cls(root):
    out = Path(root) / "food101_cls"
    out.mkdir(parents=True, exist_ok=True)
    if not (FOOD101_ROOT / "train").is_dir():
        raise SystemExit(f"{FOOD101_ROOT} 下没有 train/，先准备 Food-101")
    classes = [ln.strip() for ln in open(FOOD101_ROOT / "classes.txt") if ln.strip()]
    prompt = "What food is shown in the image? Answer with the food category."

    def build(split, cls_list):
        items = []
        for c in cls_list:
            for p in sorted((FOOD101_ROOT / split / c).glob("*.jpg")):
                items.append({"id": f"{split}_{c}_{p.stem}", "image": f"{split}/{c}/{p.name}", "prompt": prompt,
                              "label": c})
        random.Random(0).shuffle(items)
        return items

    files = {}
    for tag, cls_list in (("", classes), (f"_{FOOD101_SMALL_CLASSES}cls", classes[:FOOD101_SMALL_CLASSES])):
        for split in ("train", "test"):
            name = f"food101{tag}_{split}.json"
            data = build(split, cls_list)
            write_json(out / name, data)
            files[name] = len(data)
        write_json(out / f"class_2_id{tag}.json", {c: i for i, c in enumerate(cls_list)})
    finish(root, "food101_cls", {"image_folder": str(FOOD101_ROOT), "files": files, "num_labels": len(classes),
                                 "num_labels_small": FOOD101_SMALL_CLASSES})


# ---------------------------------------------------------------- DriveLM 按场景切出评测集
DRIVELM_EVAL_SCENE_FRAC = 0.05
DRIVELM_EVAL_N = 300


def drivelm_split(root):
    """官方 v1.1 验证集没有答案，所以从训练集按场景留出 5% 做评测：
    drivelm_train_split.json（其余场景，多轮）和 drivelm_eval_300.json（留出场景，单轮、答案较短，供生成式评测）。"""
    out = Path(root) / "drivelm"
    if not done_path(root, "drivelm").is_file():
        raise SystemExit("先运行 drivelm")
    raw = json.load(open(out / "v1_1_train_nus.json"))
    scenes = sorted(raw)
    random.Random(0).shuffle(scenes)
    held = set(scenes[: max(1, int(len(scenes) * DRIVELM_EVAL_SCENE_FRAC))])
    kf2scene = {kf: s for s, v in raw.items() for kf in v["key_frames"]}
    full = json.load(open(out / "drivelm_train_multi_image.json"))
    train = [x for x in full if kf2scene[x["id"].split("_")[1]] not in held]
    cand = []
    for x in full:
        if kf2scene[x["id"].split("_")[1]] not in held:
            continue
        hdr = x["conversations"][0]["value"].split(IMG_TOKEN)
        prefix = IMG_TOKEN.join(hdr[:-1]) + IMG_TOKEN + "\n" if len(hdr) > 1 else ""
        for i in range(0, len(x["conversations"]), 2):
            q = x["conversations"][i]["value"].split("\n")[-1] if i == 0 else x["conversations"][i]["value"]
            a = x["conversations"][i + 1]["value"]
            if len(a) <= 120:
                cand.append({"id": f"{x['id']}_{i // 2}", "image": x["image"], "conversations": [
                    {"from": "human", "value": prefix + q}, {"from": "gpt", "value": a}]})
    random.Random(1).shuffle(cand)
    write_json(out / "drivelm_train_split.json", train)
    write_json(out / "drivelm_eval_300.json", cand[:DRIVELM_EVAL_N])
    finish(root, "drivelm_split", {"image_folder": str(out), "files": {
        "drivelm_train_split.json": len(train), "drivelm_eval_300.json": min(len(cand), DRIVELM_EVAL_N)},
        "held_out_scenes": len(held), "all_scenes": len(scenes)})


DATASETS = {"r1": r1, "food101_cls": food101_cls, "mantis": mantis, "video": video, "onevision": onevision,
            "mmpr": mmpr, "drivelm": drivelm, "drivelm_split": drivelm_split}
DONE_DIR = {"mantis": "multi_image"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/data/datasets/qwen_vl_ft")
    ap.add_argument("--only", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    Path(args.root).mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.only:
        if done_path(args.root, DONE_DIR.get(name, name)).is_file() and not args.force:
            log(f"{name} 已完成，跳过")
            continue
        log(f"===== {name}（{args.root} 剩余 {free_gb(args.root):.0f} GB）")
        try:
            DATASETS[name](args.root)
        except SystemExit as e:
            log(f"{name} 失败：{e}")
            failed.append(name)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            log(f"{name} 失败：{type(e).__name__}: {e}")
            failed.append(name)
    log(f"全部结束；失败：{failed or '无'}；{args.root} 剩余 {free_gb(args.root):.0f} GB")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
