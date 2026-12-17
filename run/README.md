# run/：8×L20 上的训练示例

每个任务一个脚本，在训练镜像的容器里运行。镜像里的位置是 `/workspace/qwen_vl_ft_tools/run/`，下面的命令都假设先 `cd /workspace/qwen_vl_ft_tools`。每条命令的参数含义见训练手册（`Qwen-VL-Series-Finetune训练手册_8卡L20_2026-12-15.md`）对应的章节。

## 1. 从零开始

```bash
cd /workspace/qwen_vl_ft_tools
python check_env.py --warmup                # 环境检查，最后一行应为“全部通过”
bash run/00_download_models.sh              # Qwen3.5-9B、Qwen3.5-27B -> /data/models（后台下载）
# 数据：把本机 /data/datasets/qwen_vl_ft 整个拷到服务器同一路径（含 mix/，Food-101 在 /data/datasets/food-101）；
#      拷不过去就 bash run/01_prepare_data.sh 在服务器上重新下载，再 bash run/02_build_mix.sh
MAX_STEPS=20 bash run/10_main_9b_full.sh    # 试跑 20 步：看每步耗时和显存（输出在 q35_9b_full_try）
bash run/status.sh q35_9b_full_try
bash run/10_main_9b_full.sh                 # 正式训练，后台运行
bash run/status.sh                          # 随时查看
bash run/15_eval.sh q35_9b_full             # 训练完评测
```

## 2. 通用用法

- **后台运行。** 训练用 `setsid` 启动，与终端脱离：在网页终端里按 Ctrl+C、关闭或刷新页面都不会中断训练，不用再套 nohup / tmux。脚本启动后会跟踪日志到第一个训练步完成，然后退出。
- **查看**：`bash run/status.sh [任务名]`，显示是否在运行、进度（步数、已用 / 剩余时间）、最新 loss、可训练参数量、显存峰值，结束的任务显示 `train_runtime` 和吞吐，异常退出的打印日志最后几行。
- **停止**：`bash run/stop.sh <任务名>`。**续训**：同名任务再运行一次，仓库会从输出目录里最新的 `checkpoint-*` 继续（默认每 500 步存一个）。要从头训练就换任务名：`EXP=新名字 bash run/...`。
  保存到一半就被停掉的 checkpoint（没有 `trainer_state.json`）会让仓库续训时报 `FileNotFoundError`，脚本启动前会把它改名为 `incomplete_checkpoint-N_<时间>`（不删除），从前一个完整的 checkpoint 续训。
- **试跑**：`MAX_STEPS=N bash run/...`，任务名加 `_try`，只训练 N 步、每步打日志、不存中间 checkpoint，结束时仍会保存一次模型。正式训练前先试跑，确认显存够、速度可以接受。
- **改参数**，三种方式：
  - 追加在命令后面，同名参数以最后一个为准：`bash run/features/sft_lora.sh --learning_rate 5e-5 --lora_rank 32`
  - `EXTRA_ARGS="--learning_rate 5e-5"`，效果一样；
  - 环境变量，见下表，也可以写进 `run/env.local.sh`（从 `env.local.sh.example` 复制）。

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `D` / `FOOD101` | `/data/datasets/qwen_vl_ft` / `/data/datasets/food-101` | 数据 |
| `M9` / `M27` / `M_QWEN3VL` | `/data/models/Qwen3.5-9B` 等 | 模型（目录名要保留型号） |
| `RUNS` | `/data/qwenvl_runs` | 输出，每个任务一个目录 |
| `EXP` | 各脚本里的默认任务名 | 任务名 = 输出目录名 |
| `GPUS` | 全部 | 只用部分卡，如 `GPUS=0,1,2,3`；两个任务各用 4 张卡可以同时跑 |
| `GLOBAL_BATCH` | 128 | 全局 batch，梯度累积步数按卡数自动算 |
| `STEPS` / `EPOCHS` | 见各脚本 | 训练步数（`-1` 表示按轮数）/ 轮数 |
| `SAVE_STEPS` / `SAVE_LIMIT` | 500 / 2 | checkpoint 间隔和保留个数 |
| `MAX_STEPS` | 空 | 试跑步数 |
| `FG=1` | 0 | 前台运行（调试用） |

- **输出目录** `$RUNS/<任务名>/`：`train.log`（全部输出）、`cmd.sh`（完整命令，可以 `bash cmd.sh` 手动重跑）、`gpu.csv`（每 30 秒的显存和利用率）、`checkpoint-*`、最终模型，TensorBoard 事件在 `runs/` 下（`tensorboard --logdir $RUNS`）。`trainer_state.json` 的 `log_history` 里有每次记录的 loss 和学习率。

## 3. 脚本一览

默认模型是 Qwen3.5-9B，全局 batch 128。“默认训练量”可以用 `STEPS`、`EPOCHS` 改。

### 主实验（手册第 5 节）

| 脚本 | 任务 | DeepSpeed | 数据 | 默认训练量 |
|---|---|---|---|---|
| `00_download_models.sh` | 下载模型（`qwen3vl` / `all` 参数另下 Qwen3-VL-8B） | | | |
| `01_prepare_data.sh` | 在服务器上重新下载转换数据 | | | |
| `02_build_mix.sh` | 生成主实验的训练集和评测集 | | | |
| `10_main_9b_full.sh` | 9B 全参 | ZeRO-3 | OneVision 30 万 + DriveLM 3.8 万 | 1 轮约 2,640 步 |
| `11_main_27b_lora.sh` | 27B LoRA（视觉塔、projector 全参） | ZeRO-3 | 同上 | 1 轮 |
| `12_main_9b_lora.sh` | 对照：9B LoRA | ZeRO-2 | 同上 | 1 轮 |
| `13_main_27b_qlora.sh` | 对照：27B QLoRA | 不用（8 卡数据并行） | 同上 | 1 轮 |
| `14_merge_lora.sh <任务名>` | 合并 LoRA | CPU | | |
| `15_eval.sh <任务名或模型目录>` | 训练后评测（8 卡并行贪心解码） | | ChartQA 500 + DriveLM 300 | |
| `16_webui.sh <任务名或模型目录>` | Gradio WebUI | | | |

### 每个功能（`features/`，手册第 6 节；文件名和本机冒烟测试的名字一致）

| 脚本 | README 里的功能 | 做法 | DeepSpeed | 数据 | 默认训练量 |
|---|---|---|---|---|---|
| `sft_full.sh` | Full-finetuning | 三部分全参，分组学习率 | ZeRO-3 | OneVision 单图 | 1,000 步 |
| `sft_zero2.sh` | Deepspeed | 冻结语言模型（9B 全参 ZeRO-2 放不下） | ZeRO-2 | OneVision 单图 | 1,000 步 |
| `sft_zero3_offload.sh` | Deepspeed | 全参，参数和优化器放 CPU；分组学习率不生效（见脚本注释） | ZeRO-3 offload | OneVision 单图 | 200 步 |
| `sft_zero2_offload.sh` | Deepspeed | 全参，优化器放 CPU | ZeRO-2 offload | OneVision 单图 | 200 步 |
| `sft_no_liger_adamw8bit.sh` | liger kernel | 关 Liger、8-bit AdamW | ZeRO-3 | OneVision 单图 | 1,000 步 |
| `sft_flash_attn2.sh` | Flash Attention 2 | Qwen3-VL-8B，`FA2=1` / `FA2=0` 各跑一次对比 | ZeRO-3 | OneVision 单图 | 300 步 |
| `sft_lora.sh` | LoRA；LoRA 时训练视觉塔 | 语言模型 LoRA，视觉塔全参 | ZeRO-2 | OneVision 单图 | 1,000 步 |
| `sft_lora_vision.sh` | LoRA 时训练视觉塔 | 视觉塔也用 LoRA，关梯度检查点 | ZeRO-2 | OneVision 单图 | 1,000 步 |
| `sft_dora.sh` | LoRA（DoRA） | `--use_dora True` | ZeRO-2 | OneVision 单图 | 1,000 步 |
| `sft_qlora.sh` | QLoRA | 4-bit，冻结视觉部分，关 Liger | 不用 | OneVision 单图 | 1,000 步 |
| `sft_topk.sh` | Unfreeze top-k layer | 解冻最后 4 层语言模型、2 层视觉塔 | ZeRO-3 | OneVision 单图 | 1,000 步 |
| `sft_multi_image.sh` | Multi-image | 每条 1–9 张图 | ZeRO-3 | Mantis 8.9 万 | 1 轮约 690 步 |
| `sft_drivelm.sh` | Multi-image（驾驶） | 6 路相机，保留 `<image>` 前后换行 | ZeRO-3 | DriveLM 3.8 万 | 2 轮约 590 步 |
| `sft_video.sh` | Video training | 1 fps | ZeRO-3 | LLaVA-Video 3.2 万 | 1 轮约 250 步 |
| `sft_mixed.sh` | Mixed-modality dataset | 图文混合 batch | ZeRO-3 | OneVision 混合 50 万 | 1,000 步 |
| `sft_text_only.sh` | Mixed-modality（纯文本） | 冻结视觉部分 | ZeRO-3 | OneVision 纯文本 44 万 | 1,000 步 |
| `sft_reasoning.sh` | Reasoning Format（SFT） | `--enable_reasoning True` | ZeRO-3 | open-r1 7,673 | 3 轮约 180 步 |
| `sft_eval.sh` | Evaluation during Training | 每 500 步在 ChartQA 上生成式评测 | ZeRO-3 | OneVision 单图 | 1,000 步 |
| `dpo.sh` | DPO | 全参 | ZeRO-3 | MMPR 20 万（`DPO_DATA` 可换 RLAIF-V） | 1,000 步 |
| `dpo_lora.sh` | DPO + LoRA | 参考模型 = 关掉 adapter | ZeRO-2 | 同上 | 1,000 步 |
| `dpo_reasoning.sh` | Reasoning Format（DPO） | 两边都带推理 | ZeRO-3 | MMPR 推理对 6 万 | 1 轮约 470 步 |
| `dpo_video.sh` | DPO + video | LoRA | ZeRO-3 | LLaVA-Video 选择题 1.2 万 | 2 轮约 195 步 |
| `grpo.sh` | GRPO | 冻结语言模型，训练视觉塔（仓库 finetune_grpo.sh） | ZeRO-3 | open-r1 | 200 步 |
| `grpo_lora_reasoning.sh` | GRPO + LoRA + Reasoning | 9B 推荐的 GRPO 做法 | ZeRO-2 | open-r1 | 300 步 |
| `grpo_video.sh` | GRPO + video | LoRA | ZeRO-2 | LLaVA-Video 选择题 | 300 步 |
| `grpo_video_qwen3vl.sh` | GRPO + video（Qwen3-VL） | Qwen3-VL-8B，LoRA，FA2 | ZeRO-2 | LLaVA-Video 选择题 | 300 步 |
| `cls.sh` | Classification Finetuning | 冻结语言模型，MLP 分类头；`CLS=10` 用 10 类 | ZeRO-2 | Food-101 101 类 | 3 轮约 1,780 步 |

GRPO 的脚本会自动把仓库的 `src/train/reward_funcs.py` 换成 `reward_funcs_mc.py`（原文件备份成 `.orig`），入口是 `train_grpo_patched.py`。分类脚本会先用 `set_class_map.py` 把类别表写进仓库的 `cls_dataset.py`。

## 4. 显存、磁盘和时间

- 每个脚本开头的注释写了显存估算和注意事项。显存以试跑时 `status.sh` 的“显存峰值”为准；放不下时先降每卡 batch（`--per_device_train_batch_size 1`，梯度累积会自动加倍要手动改 `--gradient_accumulation_steps`）、降分辨率（`--image_max_pixels`），再考虑 offload。
- 磁盘：9B 全参每个 checkpoint 约 155 GB（含优化器状态，续训用），默认保留 2 个；27B / 9B LoRA 的 checkpoint 只有几百 MB 到几 GB。空间紧张时 `SAVE_LIMIT=1`。
- 时间：试跑时日志进度条里的 `s/it` 乘以总步数就是总时间，`status.sh` 也会显示剩余时间。

## 5. 本机验证情况

在本机 1×RTX 3090 上验证过（用 Qwen3.5-0.8B 代替 9B / 27B、Qwen3-VL-2B 代替 8B，图像分辨率调小）：

- `tests/check_run_scripts.sh`：4 个主实验脚本、27 个功能脚本、合并 LoRA、评测，各跑 2 步，全部通过，说明参数、数据路径、入口都对。
- 后台运行、`status.sh`、`stop.sh`、续训：训练到第 24 步时查看，存完 `checkpoint-20` 后停止，再放一个不完整的 `checkpoint-30`，同名重新启动后不完整的被改名，从第 20 步续训到结束。
- `sft_zero3_offload.sh` 的分组学习率：`--vision_lr 0` 时，zero3 下视觉塔权重 3 步后没变，zero3_offload 下 153 个张量里变了 129 个（DeepSpeed 用配置里的 AdamW，日志 `Using DeepSpeed Optimizer param name adamw as basic optimizer`）。

8 卡上没有运行过：多卡通信、9B / 27B 的实际显存和速度要在服务器上试跑确认。
