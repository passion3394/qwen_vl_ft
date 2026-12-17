#!/usr/bin/env python3
"""容器环境检查：各训练功能依赖的包能否导入、CUDA 扩展能否在 GPU 上运行、Qwen3.5 的 DeltaNet 是否走快速路径。

    python /workspace/qwen_vl_ft_tools/check_env.py            # 检查
    python /workspace/qwen_vl_ft_tools/check_env.py --warmup   # 另外编译 DeepSpeed 的 CPU Adam（offload 配置要用）

CPU Adam 按所在机器的 CPU 指令集即时编译（不能在别的机器上预编译），第一次约 1–2 分钟；
编译结果在 $TORCH_EXTENSIONS_DIR（默认 ~/.cache/torch_extensions），把它挂到宿主机目录就不用每次重编。
"""
import argparse
import importlib
import sys
import traceback

FAIL = []


def ok(msg):
    print(f"  [ok]   {msg}")


def fail(msg):
    print(f"  [FAIL] {msg}")
    FAIL.append(msg)


def short(e):
    return traceback.format_exception_only(type(e), e)[-1].strip()[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()

    print("1) Python 包")
    print(f"  python {sys.version.split()[0]} ({sys.executable})")
    mods = ["torch", "torchvision", "transformers", "huggingface_hub", "tokenizers", "accelerate", "peft", "trl",
            "deepspeed", "bitsandbytes", "liger_kernel", "flash_attn", "fla", "causal_conv1d", "datasets", "av",
            "decord", "qwen_vl_utils", "math_verify", "latex2sympy2_extended", "gradio", "sklearn", "tensorboardX",
            "wandb", "ujson"]
    for m in mods:
        try:
            mod = importlib.import_module(m)
            ok(f"{m} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            fail(f"import {m}: {short(e)}")
    try:  # --report_to tensorboard 时 HF Trainer 用的就是这个；tensorboard 的 proto 代码要求较新的 protobuf
        import tempfile

        from torch.utils.tensorboard import SummaryWriter

        w = SummaryWriter(tempfile.mkdtemp())
        w.add_scalar("check", 1.0, 0)
        w.close()
        import google.protobuf

        ok(f"TensorBoard SummaryWriter 写入（--report_to tensorboard），protobuf {google.protobuf.__version__}")
    except Exception as e:  # noqa: BLE001
        fail(f"TensorBoard SummaryWriter: {short(e)}")

    print("2) GPU 与 CUDA 扩展")
    import torch

    if not torch.cuda.is_available():
        fail("torch.cuda.is_available() 为 False")
        return
    n = torch.cuda.device_count()
    ok(f"{n} × {torch.cuda.get_device_name(0)}，torch {torch.__version__}，CUDA {torch.version.cuda}，"
       f"NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}")
    dev = torch.device("cuda", 0)
    try:
        from flash_attn import flash_attn_func

        q = torch.randn(1, 128, 8, 64, device=dev, dtype=torch.bfloat16)
        flash_attn_func(q, q, q, causal=True)
        ok("flash-attn 2 前向")
    except Exception as e:  # noqa: BLE001
        fail(f"flash-attn: {short(e)}")
    try:
        from causal_conv1d import causal_conv1d_fn

        x = torch.randn(1, 64, 32, device=dev, dtype=torch.bfloat16)
        causal_conv1d_fn(x, torch.randn(64, 4, device=dev, dtype=torch.bfloat16))
        ok("causal-conv1d 前向")
    except Exception as e:  # noqa: BLE001
        fail(f"causal-conv1d: {short(e)}")
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        B, T, H, K = 1, 64, 2, 64
        q = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
        g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32))
        beta = torch.rand(B, T, H, device=dev, dtype=torch.bfloat16)
        chunk_gated_delta_rule(q, q, q, g, beta, use_qk_l2norm_in_kernel=True)
        ok("fla chunk_gated_delta_rule（Qwen3.5 的 Gated DeltaNet 内核）")
    except Exception as e:  # noqa: BLE001
        fail(f"fla 内核: {short(e)}")
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

        fast = getattr(mq, "is_fast_path_available", None)
        if fast is None:
            print("  [--]   transformers 里没有 is_fast_path_available 标志，跳过")
        elif fast:
            ok("transformers Qwen3.5 DeltaNet 快速路径可用")
        else:
            fail("transformers Qwen3.5 DeltaNet 快速路径不可用（会退回很慢的 PyTorch 实现）")
    except Exception as e:  # noqa: BLE001
        fail(f"transformers qwen3_5: {short(e)}")
    try:
        import bitsandbytes as bnb

        lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").to(dev)
        lin(torch.randn(2, 64, device=dev, dtype=torch.bfloat16))
        ok("bitsandbytes 4-bit 线性层（QLoRA）")
    except Exception as e:  # noqa: BLE001
        fail(f"bitsandbytes: {short(e)}")
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        h = torch.randn(8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(100, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        LigerFusedLinearCrossEntropyLoss()(w, h, torch.randint(0, 100, (8,), device=dev)).backward()
        ok("liger fused linear cross entropy 前向 + 反向")
    except Exception as e:  # noqa: BLE001
        fail(f"liger: {short(e)}")
    try:
        from deepspeed.ops.adam import FusedAdam

        p = torch.nn.Parameter(torch.randn(16, device=dev))
        p.grad = torch.randn_like(p)
        FusedAdam([p]).step()
        ok("DeepSpeed FusedAdam（zero2 / zero3 配置使用）")
    except Exception as e:  # noqa: BLE001
        fail(f"DeepSpeed FusedAdam: {short(e)}")
    if args.warmup:
        try:
            from deepspeed.ops.op_builder import CPUAdamBuilder

            CPUAdamBuilder().load()
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            p = torch.nn.Parameter(torch.randn(16))
            p.grad = torch.randn_like(p)
            DeepSpeedCPUAdam([p]).step()
            ok("DeepSpeed CPU Adam 已编译并可用（zero2_offload / zero3_offload 配置使用）")
        except Exception as e:  # noqa: BLE001
            fail(f"DeepSpeed CPU Adam: {short(e)}")

    print("3) 视频读取")
    try:
        import io

        import av
        import numpy as np

        buf = io.BytesIO()
        with av.open(buf, "w", format="mp4") as c:
            s = c.add_stream("mpeg4", rate=8)
            s.width, s.height = 64, 64
            for i in range(16):
                for pkt in s.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 10, np.uint8), format="rgb24")):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)
        with open("/tmp/_check_env.mp4", "wb") as f:
            f.write(buf.getvalue())
        import decord

        vr = decord.VideoReader("/tmp/_check_env.mp4")
        ok(f"PyAV 写入 + decord 读取视频（{len(vr)} 帧）")
    except Exception as e:  # noqa: BLE001
        fail(f"视频读写: {short(e)}")

    print()
    if FAIL:
        print(f"{len(FAIL)} 项未通过")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
