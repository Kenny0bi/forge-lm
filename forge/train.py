"""The training loop: gradient accumulation, warmup + cosine, checkpointing
with exact resume, JSONL metrics, deterministic everything.

Usage:
    python forge/train.py --size s --minutes 60
    python forge/train.py --size s --minutes 60 --resume
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge.data import Batches
from forge.model import SIZES, ForgeLM
from forge.tokenizer import BPETokenizer, END_OF_TEXT

ROOT = Path(__file__).resolve().parents[1]

BATCH = 16
GRAD_ACCUM = 4          # effective batch 64 sequences = 16K tokens
PEAK_LR = 6e-4
MIN_LR = 6e-5
WARMUP_FRAC = 0.03
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
EVAL_ITERS = 20
EVAL_EVERY = 50         # in optimizer steps


def lr_at(step, total):
    warmup = max(1, int(total * WARMUP_FRAC))
    if step < warmup:
        return PEAK_LR * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, batches, step):
    model.eval()
    losses = []
    for k in range(EVAL_ITERS):
        x, y = batches.get(10_000_000 + k)  # fixed eval batches, never trained on
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--minutes", type=float, required=True,
                    help="compute budget: wall-clock training minutes")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="run", help="experiment tag, namespaces checkpoints")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(4)
    cfg = SIZES[args.size]
    model = ForgeLM(cfg)
    n_params = model.num_params()

    train_b = Batches("train", cfg.block_size, BATCH, seed=1)
    val_b = Batches("val", cfg.block_size, BATCH, seed=2)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.dim() < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=PEAK_LR, betas=(0.9, 0.95),
    )

    ckpt_path = ROOT / "checkpoints" / f"{args.size}_{args.tag}.pt"
    log_path = ROOT / "checkpoints" / f"{args.size}_{args.tag}_log.jsonl"
    start_step, elapsed_before = 0, 0.0
    # First pass estimates steps from a calibration run; a resumed run keeps
    # the original schedule so cosine decay lands where it was always going to.
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        elapsed_before = ck["elapsed"]
        total_steps = ck["total_steps"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed {args.size} at step {start_step}", flush=True)
    else:
        # calibrate steps/sec: one discarded warmup step (thread-pool and
        # allocator spin-up make it ~2x slower than steady state), then time 3
        x, y = train_b.get(0)
        _, loss = model(x, y)
        loss.backward()
        opt.zero_grad()
        t0 = time.time()
        for _ in range(3):
            _, loss = model(x, y)
            loss.backward()
            opt.zero_grad()
        per_micro = (time.time() - t0) / 3
        total_steps = max(20, int(args.minutes * 60 / (per_micro * GRAD_ACCUM)))
        print(f"calibration: {per_micro:.2f}s/micro-step, "
              f"budget {args.minutes:.0f} min -> {total_steps} optimizer steps",
              flush=True)

    tokens_per_step = BATCH * GRAD_ACCUM * cfg.block_size
    print(f"model {args.size}: {n_params:,} params, dim {cfg.dim}, "
          f"{cfg.n_layers} layers | {tokens_per_step:,} tokens/step",
          flush=True)

    t_start = time.time()
    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        for a in range(GRAD_ACCUM):
            # batch index is a pure function of (step, a): resume-deterministic
            x, y = train_b.get(step * GRAD_ACCUM + a)
            _, loss = model(x, y)
            (loss / GRAD_ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % EVAL_EVERY == 0 or step + 1 == total_steps:
            val = evaluate(model, val_b, step)
            elapsed = elapsed_before + time.time() - t_start
            tokens = (step + 1) * tokens_per_step
            flops = 6.0 * n_params * tokens
            rec = {"size": args.size, "params": n_params, "step": step + 1,
                   "total_steps": total_steps, "train_loss": round(loss.item(), 4),
                   "val_loss": round(val, 4), "lr": lr, "tokens": tokens,
                   "flops": flops, "elapsed_s": round(elapsed, 1),
                   "tok_per_s": round(tokens / elapsed, 1)}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{args.size} step {step + 1}/{total_steps} | "
                  f"val {val:.4f} | {rec['tok_per_s']:,.0f} tok/s | "
                  f"{elapsed / 60:.1f} min", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "elapsed": elapsed,
                        "total_steps": total_steps, "config": vars(cfg),
                        "torch_rng": torch.get_rng_state()}, ckpt_path)

    # closing sample
    tok = BPETokenizer.load(ROOT / "data" / "tokenizer.json")
    eot = tok.special_ids[END_OF_TEXT]
    idx = torch.tensor([[eot]])
    out = model.generate(idx, 200, eos_id=eot)
    sample = tok.decode(out[0].tolist())
    (ROOT / "checkpoints" / f"{args.size}_{args.tag}_sample.txt").write_text(sample)
    print("--- sample ---\n" + sample, flush=True)


if __name__ == "__main__":
    main()
