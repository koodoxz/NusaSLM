"""REQ-SLM-005 / 009: Supervised Fine-Tuning (SFT) & Multi-Turn Chat SFT for NusaSLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Sequence, Set, Tuple

import torch
import yaml
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

from nusaslm.export import export_to_gguf
from nusaslm.model import ModelConfig, NusaTransformer
from nusaslm.tokenizer import NusaTokenizer
from nusaslm.train import (
    QA_FOCUSED_SUJET_CAPS,
    TrainConfig,
    build_chat_sft_example,
    get_lr,
    load_checkpoint,
    sample_balanced_sujet_conversations,
    save_checkpoint,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHRASEBANK = Path(r"D:\Pato\Dataset\phrasebank\FinancialPhraseBank-v1.0\Sentences_50Agree.txt")
LABEL_MAP = {0: "bearish", 1: "bullish", 2: "neutral"}


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _load_held_out_hashes(eval_dir: Path) -> Set[str]:
    hashes: Set[str] = set()
    for fname in ("twitter_fin_val.jsonl", "phrasebank_val.jsonl", "topic_val.jsonl"):
        p = eval_dir / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    hashes.add(_norm_hash(json.loads(line).get("text", "")))
    return hashes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run NusaSLM SFT / Chat SFT")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--config", default="configs/nano_35m.yaml")
    p.add_argument("--ckpt", default="artifacts/ckpt_best.pt")
    p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--phrasebank-path", default=str(DEFAULT_PHRASEBANK))
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--include-sujet", action="store_true")
    p.add_argument("--max-sujet-rows", type=int, default=60000)
    p.add_argument("--include-alpaca", action="store_true", help="Include clean gbharti/finance-alpaca QA rows (SHA-256 deduplicated)")
    p.add_argument("--max-alpaca-rows", type=int, default=25000)
    p.add_argument("--qa-focused", action="store_true", help="Use QA-heavy Sujet caps to avoid single-word label collapse")
    p.add_argument("--sentiment-repeat", type=int, default=1, help="Upsample factor for twitter-financial-news-sentiment")
    p.add_argument("--save-every-epoch", action="store_true", help="Save checkpoint after each epoch")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA for faster SFT")
    p.add_argument("--log-every", type=int, default=200, help="Log progress every N optimizer steps")
    p.add_argument("--night-school-jsonl", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg_path = Path(args.config) if Path(args.config).is_absolute() else (root / args.config)
    tok_path = Path(args.tokenizer) if Path(args.tokenizer).is_absolute() else (root / args.tokenizer)
    ckpt_path = Path(args.ckpt) if Path(args.ckpt).is_absolute() else (root / args.ckpt)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig(**yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    tok = NusaTokenizer.load(tok_path)
    raw_model = NusaTransformer(cfg).to(device)
    load_checkpoint(ckpt_path, raw_model, map_location=device)
    model = torch.compile(raw_model) if (args.compile and device == "cuda") else raw_model

    held_out = _load_held_out_hashes(root / "data" / "eval")
    sft_conversations: List[Sequence[Tuple[str, str]]] = []

    ds_tw = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    sent_repeat = max(1, args.sentiment_repeat)
    for row in ds_tw:
        txt = (row.get("text") or "").strip()
        if txt and _norm_hash(txt) not in held_out:
            pair = (
                f"Classify financial sentiment (bearish, bullish, neutral): {txt}",
                LABEL_MAP[int(row["label"])],
            )
            sft_conversations.extend([[pair]] * sent_repeat)

    pb_path = Path(args.phrasebank_path)
    if pb_path.exists():
        pb_rows = []
        for line in pb_path.read_text(encoding="latin-1").splitlines():
            if "@" in line:
                sent, lbl = line.rsplit("@", 1)
                lbl = lbl.strip().lower()
                if sent.strip() and lbl in ("positive", "negative", "neutral"):
                    pb_rows.append((sent.strip(), lbl))
        for sent, lbl in pb_rows[: int(len(pb_rows) * 0.85)]:
            if _norm_hash(sent) not in held_out:
                sft_conversations.append([
                    (f"Classify financial sentence (positive, negative, neutral): {sent}", lbl)
                ])

    if args.include_sujet:
        ds_sujet = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train")
        sujet_caps = QA_FOCUSED_SUJET_CAPS if args.qa_focused else None
        sujet_convs = sample_balanced_sujet_conversations(
            ds_sujet,
            held_out_hashes=held_out,
            task_caps=sujet_caps,
            seed=42,
        )
        sft_conversations.extend(sujet_convs[: args.max_sujet_rows])

    if args.include_alpaca:
        seen_first = {_norm_hash(c[0][0]) for c in sft_conversations if c} | set(held_out)
        ds_alpaca = load_dataset("gbharti/finance-alpaca", split="train")
        alpaca_rows: List[List[Tuple[str, str]]] = []
        for row in ds_alpaca:
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            prompt = f"{inst}\n{inp}".strip() if inp else inst
            h = _norm_hash(prompt)
            if prompt and out and h not in seen_first:
                seen_first.add(h)
                alpaca_rows.append([(prompt, out)])
        random.Random(42).shuffle(alpaca_rows)
        sft_conversations.extend(alpaca_rows[: args.max_alpaca_rows])

    if args.night_school_jsonl:
        ns_path = Path(args.night_school_jsonl)
        if ns_path.exists():
            for line in ns_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    sft_conversations.append([(rec["prompt"], rec["answer"])])

    random.Random(42).shuffle(sft_conversations)
    xs, ys = [], []
    seq_len = min(args.seq_len, cfg.context_length)
    for turns in sft_conversations:
        x, y = build_chat_sft_example(tok, turns=turns, context_length=seq_len)
        if (y >= 0).sum().item() > 0:
            xs.append(x)
            ys.append(y)

    ds = TensorDataset(torch.stack(xs), torch.stack(ys))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=(device == "cuda"))
    total_steps = max(1, (len(loader) // max(1, args.grad_accum)) * args.epochs)
    print(f"SFT_READY: examples={len(ds)} batches_per_epoch={len(loader)} total_steps={total_steps} qa_focused={args.qa_focused} sentiment_repeat={sent_repeat}", flush=True)

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=(device == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    tcfg = TrainConfig(max_steps=total_steps, warmup_steps=max(20, total_steps // 10), lr=args.lr, min_lr=args.lr * 0.1)

    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        ep_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for idx, (bx, by) in enumerate(loader):
            lr = get_lr(min(step, total_steps - 1), tcfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            bx, by = bx.to(device), by.to(device)
            model.train()
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(bx, targets=by)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss at step {step}")
            scaled = loss / max(1, args.grad_accum)
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            ep_loss += float(loss.item())

            if (idx + 1) % max(1, args.grad_accum) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if args.log_every > 0 and step % args.log_every == 0:
                    print(f"SFT_STEP {step}/{total_steps} ep={ep+1} lr={lr:.2e} loss={float(loss.item()):.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        print(f"SFT_EPOCH {ep+1}/{args.epochs} mean_loss={ep_loss/max(1, len(loader)):.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        if args.save_every_epoch:
            ep_ckpt = out_dir / f"{cfg.model_name}-ckpt_sft_ep{ep+1}.pt"
            save_checkpoint(ep_ckpt, raw_model, optimizer, step, ep_loss / max(1, len(loader)))
            print(f"SFT_SAVED_EPOCH_CKPT: {ep_ckpt}", flush=True)

    sft_ckpt = out_dir / f"{cfg.model_name}-ckpt_sft.pt"
    save_checkpoint(sft_ckpt, raw_model, optimizer, step, ep_loss / max(1, len(loader)))
    gguf_out = out_dir / f"{cfg.model_name}-sft-f16.gguf"
    export_to_gguf(raw_model, tok, gguf_out, dtype="f16")
    print(f"SFT_EXPORTED_GGUF: {gguf_out} ({gguf_out.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
