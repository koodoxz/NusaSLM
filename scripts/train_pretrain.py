"""REQ-SLM-004 / 006 / 007: End-to-end Pre-Training, Validation, and GGUF Export CLI."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from nusaslm.data import MemmapTokenDataset
from nusaslm.eval import compute_perplexity
from nusaslm.export import export_to_gguf
from nusaslm.model import ModelConfig, NusaTransformer
from nusaslm.tokenizer import NusaTokenizer
from nusaslm.train import TrainConfig, get_lr, load_checkpoint, save_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NusaSLM from scratch")
    p.add_argument("--config", default="configs/nano_35m.yaml")
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--train-bin", default="data/shards/train.bin")
    p.add_argument("--val-bin", default="data/shards/val.bin")
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor as fraction of --lr")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-weights",
        default=None,
        help="Load model weights only (fresh optimizer, step=0) for domain annealing",
    )
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on Linux/CUDA A100")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _sample_batch(data: np.ndarray, batch_size: int, ctx: int, rng: np.random.Generator, device: str):
    max_start = len(data) - ctx - 1
    ix = rng.integers(0, max_start, size=batch_size)
    chunks = np.stack([data[i : i + ctx + 1] for i in ix]).astype(np.int64)
    x = torch.from_numpy(chunks[:, :-1])
    y = torch.from_numpy(chunks[:, 1:])
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    cfg = ModelConfig(**yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    tok = NusaTokenizer.load(args.tokenizer)
    assert cfg.vocab_size == tok.vocab_size, f"Vocab mismatch: {cfg.vocab_size} vs {tok.vocab_size}"

    train_ds = MemmapTokenDataset(args.train_bin, cfg.context_length)
    val_ds = MemmapTokenDataset(args.val_bin, cfg.context_length)
    train_data = train_ds.data
    rng = np.random.default_rng(args.seed)

    # Fixed deterministic validation subset (32 batches)
    val_batches = []
    step_stride = max(1, len(val_ds) // (32 * args.batch_size))
    for i in range(0, min(len(val_ds), 32 * args.batch_size * step_stride), args.batch_size * step_stride):
        xs, ys = [], []
        for b in range(args.batch_size):
            if i + b < len(val_ds):
                x, y = val_ds[i + b]
                xs.append(x)
                ys.append(y)
        if xs:
            val_batches.append((torch.stack(xs), torch.stack(ys)))

    raw_model = NusaTransformer(cfg).to(device)
    try:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=use_amp
        )
    except TypeError:
        optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    tcfg = TrainConfig(
        max_steps=args.steps,
        warmup_steps=max(10, args.steps // 10),
        lr=args.lr,
        min_lr=args.lr * args.min_lr_ratio,
    )

    start_step = 0
    best_val = float("inf")
    if args.init_weights and args.resume:
        raise ValueError("Pass only one of --init-weights or --resume")
    if args.init_weights and Path(args.init_weights).exists():
        meta = load_checkpoint(args.init_weights, raw_model, optimizer=None, map_location=device)
        print(f"INIT_WEIGHTS_LOADED: {args.init_weights} (src_step={meta['step']})", flush=True)
    elif args.resume and Path(args.resume).exists():
        meta = load_checkpoint(args.resume, raw_model, optimizer, map_location=device)
        start_step = meta["step"]
        if meta["val_loss"] is not None:
            best_val = meta["val_loss"]

    model = torch.compile(raw_model) if (args.compile and use_amp) else raw_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    steps_done = 0
    toks_per_step = args.batch_size * args.grad_accum * cfg.context_length
    for step in range(start_step, args.steps):
        lr = get_lr(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = _sample_batch(train_data, args.batch_size, cfg.context_length, rng, device)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, targets=y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}")
            scaled = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            accum_loss += float(loss.item()) / args.grad_accum

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip)
            optimizer.step()
        steps_done += 1

        if step % args.eval_every == 0 or step == args.steps - 1:
            ev = compute_perplexity(raw_model, val_batches, device=device)
            elapsed = time.time() - t0
            tok_per_s = (steps_done * toks_per_step) / max(1e-6, elapsed)
            vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if use_amp else 0.0
            rec = {
                "step": step,
                "lr": round(lr, 6),
                "train_loss": round(accum_loss, 4),
                "val_loss": round(ev["val_loss"], 4),
                "perplexity": round(ev["perplexity"], 2),
                "tok_per_s": round(tok_per_s, 1),
                "elapsed_s": round(elapsed, 1),
                "peak_vram_mb": round(vram_mb, 1),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

            save_checkpoint(out_dir / "ckpt_latest.pt", raw_model, optimizer, step + 1, ev["val_loss"])
            if ev["val_loss"] < best_val:
                best_val = ev["val_loss"]
                save_checkpoint(out_dir / "ckpt_best.pt", raw_model, optimizer, step + 1, ev["val_loss"])

    gguf_path = out_dir / f"{cfg.model_name}-f16.gguf"
    export_to_gguf(raw_model, tok, gguf_path, dtype="f16")
    print(f"EXPORTED_GGUF: {gguf_path} ({gguf_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
