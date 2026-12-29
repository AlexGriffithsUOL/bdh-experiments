# Copyright Pathway Technology, Inc.
# Modified: device selection (CUDA / Intel XPU / MPS / CPU), validation loss,
# checkpointing + resume, gradient accumulation, CLI, metrics log.

import argparse
import dataclasses
import json
import os
import time
from contextlib import nullcontext

import bdh
import numpy as np
import requests
import torch

input_file_path = os.path.join(os.path.dirname(__file__), "input.txt")


def parse_args():
    p = argparse.ArgumentParser(description="Train BDH on tiny Shakespeare")
    p.add_argument("--run-name", default="shakespeare", help="outputs go to runs/<run-name>/")
    p.add_argument("--device", default="auto", help="auto | cuda | xpu | mps | cpu")
    p.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32, help="effective batch size")
    p.add_argument("--micro-batch-size", type=int, default=None,
                   help="per-forward batch; batch-size must be a multiple (default: batch-size)")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--eval-interval", type=int, default=500, help="val loss + checkpoint every N steps")
    p.add_argument("--eval-iters", type=int, default=50, help="batches per split when estimating loss")
    p.add_argument("--resume", action="store_true", help="resume from runs/<run-name>/last.pt")
    p.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    p.add_argument("--seed", type=int, default=1337)
    # Model size overrides (defaults = BDHConfig, the 25M / n=32,768 setting)
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--mlp-mult", type=int, default=None, help="mlp_internal_dim_multiplier")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# PCI device id -> ocloc target, for Intel GPUs whose IP version Triton's lookup can't map
# (it then calls ocloc with an empty "-device" and torch.compile fails). Extend as needed.
_XPU_TRITON_ARCH = {
    0x5693: "dg2-g11",  # Arc A370M (ACM-G11)
}


def configure_xpu_triton(device):
    """Set TRITON_INTEL_DEVICE_ARCH for known GPUs unless the user already set it."""
    if device.type != "xpu" or os.environ.get("TRITON_INTEL_DEVICE_ARCH"):
        return
    dev_id = torch.xpu.get_device_properties(device).device_id
    if (arch := _XPU_TRITON_ARCH.get(dev_id)) is not None:
        os.environ["TRITON_INTEL_DEVICE_ARCH"] = arch
        print(f"Set TRITON_INTEL_DEVICE_ARCH={arch} for device 0x{dev_id:04x}")


def pick_dtype(name, device):
    if name != "auto":
        return name
    if device.type == "cuda":
        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if device.type == "xpu":
        return "bfloat16"  # Arc (Xe-HPG) supports bf16 on its XMX units
    return "float32"


def fetch_data():
    if not os.path.exists(input_file_path):
        data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        with open(input_file_path, "w") as f:
            f.write(requests.get(data_url).text)


def get_batch(split, batch_size, block_size, device):
    # treat the file as bytes
    data = np.memmap(input_file_path, dtype=np.uint8, mode="r")
    n = int(0.9 * len(data))
    data = data[:n] if split == "train" else data[n:]
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        # pinned memory allows an asynchronous host-to-device copy
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, args, ctx, device):
    """Mean loss over eval_iters random batches of each split."""
    model.eval()
    out = {}
    mb = args.micro_batch_size
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(split, mb, args.block_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(path, raw_model, optimizer, scaler, step, best_val, args, config):
    tmp = path + ".tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "best_val": best_val,
            "model_config": dataclasses.asdict(config),
            "args": vars(args),
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic: an interrupted save never corrupts the old file


def main():
    args = parse_args()
    if args.micro_batch_size is None:
        args.micro_batch_size = args.batch_size
    assert args.batch_size % args.micro_batch_size == 0, "batch-size must be a multiple of micro-batch-size"
    grad_accum = args.batch_size // args.micro_batch_size

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = (
        torch.amp.autocast(device_type=device.type, dtype=ptdtype)
        if device.type in ("cuda", "xpu") and dtype != "float32"
        else nullcontext()
    )
    scaler = torch.amp.GradScaler(device=device.type, enabled=(dtype == "float16"))
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if device.type == "xpu":
        print(f"XPU device: {torch.xpu.get_device_name(device)}")
        configure_xpu_triton(device)
    print(f"Using device: {device} with dtype {dtype}; batch {args.batch_size} "
          f"= {args.micro_batch_size} x {grad_accum} accumulation steps")

    run_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    fetch_data()

    overrides = {
        "n_layer": args.n_layer,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "mlp_internal_dim_multiplier": args.mlp_mult,
    }
    config = bdh.BDHConfig(**{k: v for k, v in overrides.items() if v is not None})

    start_step, best_val = 0, float("inf")
    ckpt = None
    if args.resume:
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        config = bdh.BDHConfig(**ckpt["model_config"])  # the checkpoint's architecture wins
        start_step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"Resuming from {last_path} at step {start_step} (best val {best_val:.4f})")

    raw_model = bdh.BDH(config).to(device)
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        del ckpt
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"Model: {config} -> {n_params / 1e6:.1f}M parameters")
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"model_config": dataclasses.asdict(config), "args": vars(args)}, f, indent=2)

    model = raw_model if args.no_compile else torch.compile(raw_model)

    def evaluate_and_checkpoint(step):
        nonlocal best_val
        losses = estimate_loss(model, args, ctx, device)
        improved = losses["val"] < best_val
        best_val = min(best_val, losses["val"])
        save_checkpoint(last_path, raw_model, optimizer, scaler, step, best_val, args, config)
        if improved:
            save_checkpoint(best_path, raw_model, optimizer, scaler, step, best_val, args, config)
        print(f"[eval] step {step}: train {losses['train']:.4f} val {losses['val']:.4f}"
              f"{' (new best, saved best.pt)' if improved else ''}")
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": step, "train_loss": losses["train"], "val_loss": losses["val"],
                                "elapsed_s": round(time.time() - t0, 1)}) + "\n")

    t0 = time.time()
    loss_acc, loss_steps = 0.0, 0
    x, y = get_batch("train", args.micro_batch_size, args.block_size, device)
    for step in range(start_step, args.max_iters):
        for _ in range(grad_accum):
            with ctx:
                _, loss = model(x, y)
            x, y = get_batch("train", args.micro_batch_size, args.block_size, device)  # prefetch next
            scaler.scale(loss / grad_accum).backward()
            loss_acc += loss.item() / grad_accum
        loss_steps += 1
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0:
            dt = time.time() - t0
            print(f"Step: {step}/{args.max_iters} loss {loss_acc / loss_steps:.3f} ({dt:.0f}s elapsed)")
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "train_loss_running": loss_acc / loss_steps,
                                    "elapsed_s": round(dt, 1)}) + "\n")
            loss_acc, loss_steps = 0.0, 0
        if step > start_step and step % args.eval_interval == 0:
            evaluate_and_checkpoint(step)

    evaluate_and_checkpoint(args.max_iters)

    print("Training done, now generating a sample ")
    raw_model.eval()  # uncompiled: generate() changes sequence length every step
    prompt = torch.tensor(bytearray("To be or ", "utf-8"), dtype=torch.long, device=device).unsqueeze(0)
    with ctx:
        ret = raw_model.generate(prompt, max_new_tokens=100, top_k=3)
    print(bytes(ret.to(torch.uint8).to("cpu").squeeze(0)).decode(errors="backslashreplace"))


if __name__ == "__main__":
    main()
