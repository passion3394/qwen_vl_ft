冒烟测试脚本，在容器里每个功能只跑几步，确认能启动、能前向反向、能保存。

| 文件 | 作用 |
|---|---|
| `make_smoke_data.py` | 从转换好的数据里每种取 32 条，生成小数据集和 `image_folders.json`；`--only 名字...` 只重新生成其中几份 |
| `smoke_all.sh` | 容器内运行；README「Supported Features」每一项、每种数据格式各一个测试，外加合并 LoRA、训练后评测、WebUI |
| `run_smoke_docker.sh` | 宿主机上运行：启动容器，挂载数据、模型、缓存和本目录，再调用 `smoke_all.sh` |
| `check_run_scripts.sh` | 宿主机上运行：把 `run/` 下的训练示例逐个跑 2 步（小模型、小分辨率、前台），确认参数、数据路径、入口都对；`check_run_scripts_inner.sh` 是它在容器里执行的部分 |
| `video_generate_check.py` | 单独复现 transformers 5.3 视频 generate 的 `get_rope_index` 问题，并验证 `tools/qwen_video_generate_patch.py` |

```bash
python tests/make_smoke_data.py --root /data/datasets/qwen_vl_ft --out /data/datasets/qwen_vl_ft/_smoke
bash tests/run_smoke_docker.sh                         # 全部，结果在 $CACHE/smoke/summary.txt
bash tests/run_smoke_docker.sh sft_full dpo grpo       # 只跑几个
bash tests/run_smoke_docker.sh grpo_zero3_orig         # 对照：原 GRPO 入口 + ZeRO-3，预期失败
bash tests/check_run_scripts.sh                        # run/ 下的示例脚本，结果在 $CACHE/run_check/summary.txt
```

镜像名从 `docker/image.env` 读（不入库；`cp docker/image.env.example docker/image.env` 后填写），也可以用 `IMG=<镜像名>` 指定。
`merge_lora`、`eval_generate`、`webui` 依赖 `sft_lora` 的输出，`merge_lora_grpo` 依赖 `grpo_lora_reasoning` 的输出。
单卡 24 GB 放不下 0.8B 全参 ZeRO-2 的优化器状态，所以 `sft_zero2`、`grpo`、`grpo_video` 冻结了语言模型，`dpo_video` 用 LoRA；8 卡时没有这个限制。
