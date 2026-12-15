"""REQ-SLM-005: Supervised Fine-Tuning (SFT) on top of NusaSLM-Nano pre-trained checkpoint."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

from nusaslm.export import export_to_gguf
from nusaslm.model import ModelConfig, NusaTransformer
from nusaslm.tokenizer import NusaTokenizer
from nusaslm.train import TrainConfig, get_lr, load_checkpoint, save_checkpoint
from nusaslm.train.sft import build_sft_example

ROOT = Path(r"D:\Pato\NusaSLM")
PHRASEBANK_PATH = Path(r"D:\Pato\Dataset\phrasebank\FinancialPhraseBank-v1.0\Sentences_50Agree.txt")
LABEL_MAP = {0: "bearish", 1: "bullish", 2: "neutral"}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig(**yaml.safe_load((ROOT / "configs" / "nano_35m.yaml").read_text(encoding="utf-8")))
    tok = NusaTokenizer.load(ROOT / "artifacts" / "tokenizer.json")
    model = NusaTransformer(cfg).to(device)
    load_checkpoint(ROOT / "artifacts" / "ckpt_best.pt", model, map_location=device)

    sft_pairs = []
    ds_tw = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    for row in ds_tw:
        txt = (row.get("text") or "").strip()
        if txt:
            sft_pairs.append((
                f"Classify financial sentiment (bearish, bullish, neutral): {txt}",
                LABEL_MAP[int(row["label"])],
            ))

    if PHRASEBANK_PATH.exists():
        pb_rows = []
        for line in PHRASEBANK_PATH.read_text(encoding="latin-1").splitlines():
            if "@" in line:
                sent, lbl = line.rsplit("@", 1)
                lbl = lbl.strip().lower()
                if sent.strip() and lbl in ("positive", "negative", "neutral"):
                    pb_rows.append((sent.strip(), lbl))
        for sent, lbl in pb_rows[: int(len(pb_rows) * 0.85)]:
            sft_pairs.append((
                f"Classify financial sentence (positive, negative, neutral): {sent}",
                lbl,
            ))

    random.Random(42).shuffle(sft_pairs)
    xs, ys = [], []
    seq_len = 128
    for prompt, ans in sft_pairs:
        x, y = build_sft_example(tok, prompt, ans, context_length=seq_len)
        xs.append(x)
        ys.append(y)

    ds = TensorDataset(torch.stack(xs), torch.stack(ys))
    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True)
    epochs = 2
    total_steps = len(loader) * epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    tcfg = TrainConfig(max_steps=total_steps, warmup_steps=max(20, total_steps // 10), lr=1e-4, min_lr=1e-5)

    step = 0
    t0 = time.time()
    for ep in range(epochs):
        ep_loss = 0.0
        for bx, by in loader:
            lr = get_lr(step, tcfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            bx, by = bx.to(device), by.to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(bx, targets=by)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            step += 1
        print(f"SFT_EPOCH {ep+1}/{epochs} mean_loss={ep_loss/len(loader):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    sft_ckpt = ROOT / "artifacts" / "ckpt_sft.pt"
    save_checkpoint(sft_ckpt, model, optimizer, step, ep_loss / len(loader))
    gguf_out = ROOT / "artifacts" / "nusaslm-nano-35m-sft-f16.gguf"
    export_to_gguf(model, tok, gguf_out, dtype="f16")
    print(f"SFT_EXPORTED_GGUF: {gguf_out} ({gguf_out.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
