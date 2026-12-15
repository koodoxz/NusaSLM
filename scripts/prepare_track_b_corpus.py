"""Prepare Track B (Financial & Macro Domain) corpus, train BPE tokenizer, and shard uint16 bins."""

from __future__ import annotations

import json
from pathlib import Path
from datasets import load_dataset

from nusaslm.data import clean_and_split_documents, shard_documents
from nusaslm.tokenizer import NusaTokenizer

ROOT = Path(r"D:\Pato\NusaSLM")
PHRASEBANK_PATH = Path(r"D:\Pato\Dataset\phrasebank\FinancialPhraseBank-v1.0\Sentences_50Agree.txt")
LABEL_MAP = {0: "bearish", 1: "bullish", 2: "neutral"}


def main() -> None:
    raw_train_docs = []

    # 1. Finance-Alpaca (68.9k financial Q&A)
    ds_alpaca = load_dataset("gbharti/finance-alpaca", split="train")
    for row in ds_alpaca:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not inst or not out:
            continue
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        raw_train_docs.append(f"<|user|> {prompt} <|assistant|> {out}")

    # 2. Twitter Financial News Sentiment (train split only; validation kept strictly held-out)
    ds_tw_tr = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    for row in ds_tw_tr:
        txt = (row.get("text") or "").strip()
        lbl = LABEL_MAP.get(int(row["label"]), "neutral")
        if txt:
            raw_train_docs.append(
                f"<|user|> Classify financial sentiment (bearish, bullish, neutral): {txt} <|assistant|> {lbl}"
            )

    ds_tw_val = load_dataset("zeroshot/twitter-financial-news-sentiment", split="validation")
    eval_dir = ROOT / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / "twitter_fin_val.jsonl").open("w", encoding="utf-8") as f:
        for row in ds_tw_val:
            f.write(json.dumps({"text": row["text"], "label": LABEL_MAP[int(row["label"])]}) + "\n")

    # 3. Local FinancialPhraseBank (85% train, 15% held-out eval)
    pb_rows = []
    if PHRASEBANK_PATH.exists():
        for line in PHRASEBANK_PATH.read_text(encoding="latin-1").splitlines():
            if "@" in line:
                sent, lbl = line.rsplit("@", 1)
                lbl = lbl.strip().lower()
                if sent.strip() and lbl in ("positive", "negative", "neutral"):
                    pb_rows.append((sent.strip(), lbl))
        split_idx = int(len(pb_rows) * 0.85)
        for sent, lbl in pb_rows[:split_idx]:
            raw_train_docs.append(
                f"<|user|> Classify financial sentence (positive, negative, neutral): {sent} <|assistant|> {lbl}"
            )
        with (eval_dir / "phrasebank_val.jsonl").open("w", encoding="utf-8") as f:
            for sent, lbl in pb_rows[split_idx:]:
                f.write(json.dumps({"text": sent, "label": lbl}) + "\n")

    train_docs, val_docs, stats = clean_and_split_documents(
        raw_train_docs, val_ratio=0.02, min_chars=25, seed=42
    )
    print("CORPUS_STATS:", json.dumps(stats))

    # Train 16,384-vocab Byte-Level BPE strictly on train_docs
    tok = NusaTokenizer.train_from_iterator(train_docs, vocab_size=16384, min_frequency=2)
    tok_path = ROOT / "artifacts" / "tokenizer.json"
    tok.save(tok_path)
    print("TOKENIZER_SAVED:", tok_path, "vocab_size=", tok.vocab_size)

    # Shard uint16 bins
    n_train_tok = shard_documents(train_docs, tok, ROOT / "data" / "shards" / "train.bin")
    n_val_tok = shard_documents(val_docs, tok, ROOT / "data" / "shards" / "val.bin")
    print(f"SHARDS_READY: train_tokens={n_train_tok:,} val_tokens={n_val_tok:,}")


if __name__ == "__main__":
    main()
