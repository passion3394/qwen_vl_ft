对 Qwen-VL-Series-Finetune（提交 67078206）源码的修复，install_train_env.sh 在检出后用 `git apply` 打上。

| 补丁 | 问题 | 现象 |
|---|---|---|
| 0001-dpo-reasoning-bool.patch | `src/dataset/dpo_dataset.py` 判断“两边是否都有推理”时比较的是两段推理文本本身，不是布尔值；两段推理内容不同就判为不一致 | `--enable_reasoning True` 的 DPO 每条样本都报 `Each DPO sample must provide both chosen_reasoning and rejected_reasoning, or neither of them.` |
| 0002-grpo-lora-vision-and-save.patch | `src/train/train_grpo.py` 的两处 LoRA 问题。GRPO 的 LoRA 是 TRL 在 `GRPOTrainer` 里用 `get_peft_model` 包装的：(1) 包装会冻结 LoRA 以外的全部参数，SFT / DPO 脚本包装后会按 `--freeze_vision_tower` / `--freeze_merger` 重新打开视觉塔和 projector，GRPO 脚本没有；(2) 训练结束保存时用的是脚本里没包装的 `model`，不是 `trainer.model`（PeftModel），`non_lora_state_dict.bin` 还存了全部非 LoRA 参数 | (1) GRPO + LoRA 时 `--freeze_vision_tower False`、`--freeze_merger False` 不起作用，视觉塔和 projector 不训练，不报错；(2) 输出目录里只有 `model.safetensors`（实际是 LoRA 权重）、没有 `adapter_config.json`，`merge_lora_weights.py` 把它当完整模型加载，基础权重全部缺失、被随机初始化，仍然写出“合并后的模型”并返回 0。训练中保存的 `checkpoint-*` 不受 (2) 影响 |

其余问题出在 transformers 5.3 / TRL 0.25 与仓库代码的组合上，没有改源码，而是用 tools/ 里的入口脚本在运行时打补丁
（train_grpo_patched.py、serve_app.py、qwen_video_generate_patch.py），见训练手册。
