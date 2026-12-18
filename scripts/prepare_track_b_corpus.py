"""Prepare Track B (Financial & Macro Domain) corpus, train BPE tokenizer, and shard uint16 bins."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Set

from datasets import load_dataset

from nusaslm.data import clean_and_split_documents, shard_documents
from nusaslm.tokenizer import NusaTokenizer

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHRASEBANK = Path(r"D:\Pato\Dataset\phrasebank\FinancialPhraseBank-v1.0\Sentences_50Agree.txt")
LABEL_MAP = {0: "bearish", 1: "bullish", 2: "neutral"}


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare NusaSLM Track B corpus and shards")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--phrasebank-path", default=str(DEFAULT_PHRASEBANK))
    p.add_argument("--out-dir", default=None, help="Defaults to <root>/artifacts for tokenizer")
    p.add_argument("--include-sujet", action="store_true", help="Include sujet-ai/Sujet-Finance-Instruct-177k")
    p.add_argument("--vocab-size", type=int, default=16384)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    tok_dir = Path(args.out_dir).resolve() if args.out_dir else (root / "artifacts")
    tok_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = root / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    held_out_hashes: Set[str] = set()
    raw_train_docs = []

    # 1. Held-out splits first (never leaked into train/tokenizer)
    ds_tw_val = load_dataset("zeroshot/twitter-financial-news-sentiment", split="validation")
    with (eval_dir / "twitter_fin_val.jsonl").open("w", encoding="utf-8") as f:
        for row in ds_tw_val:
            txt = (row.get("text") or "").strip()
            if txt:
                held_out_hashes.add(_norm_hash(txt))
                f.write(json.dumps({"text": txt, "label": LABEL_MAP[int(row["label"])]}) + "\n")

    ds_topic_val = load_dataset("zeroshot/twitter-financial-news-topic", split="validation")
    with (eval_dir / "topic_val.jsonl").open("w", encoding="utf-8") as f:
        for row in ds_topic_val:
            txt = (row.get("text") or "").strip()
            if txt:
                held_out_hashes.add(_norm_hash(txt))
                f.write(json.dumps({"text": txt, "label": int(row["label"])}) + "\n")

    # 2. Local FinancialPhraseBank (85% train, 15% held-out eval)
    pb_path = Path(args.phrasebank_path)
    if pb_path.exists():
        pb_rows = []
        for line in pb_path.read_text(encoding="latin-1").splitlines():
            if "@" in line:
                sent, lbl = line.rsplit("@", 1)
                lbl = lbl.strip().lower()
                if sent.strip() and lbl in ("positive", "negative", "neutral"):
                    pb_rows.append((sent.strip(), lbl))
        split_idx = int(len(pb_rows) * 0.85)
        for sent, lbl in pb_rows[split_idx:]:
            held_out_hashes.add(_norm_hash(sent))
        with (eval_dir / "phrasebank_val.jsonl").open("w", encoding="utf-8") as f:
            for sent, lbl in pb_rows[split_idx:]:
                f.write(json.dumps({"text": sent, "label": lbl}) + "\n")
        for sent, lbl in pb_rows[:split_idx]:
            raw_train_docs.append(
                f"<|user|> Classify financial sentence (positive, negative, neutral): {sent} <|assistant|> {lbl}"
            )

    # 3. Finance-Alpaca (68.9k financial Q&A)
    ds_alpaca = load_dataset("gbharti/finance-alpaca", split="train")
    for row in ds_alpaca:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not inst or not out:
            continue
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        if _norm_hash(prompt) not in held_out_hashes:
            raw_train_docs.append(f"<|user|> {prompt} <|assistant|> {out}")

    # 4. Twitter Financial News Sentiment (train split only)
    ds_tw_tr = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    for row in ds_tw_tr:
        txt = (row.get("text") or "").strip()
        lbl = LABEL_MAP.get(int(row["label"]), "neutral")
        if txt and _norm_hash(txt) not in held_out_hashes:
            raw_train_docs.append(
                f"<|user|> Classify financial sentiment (bearish, bullish, neutral): {txt} <|assistant|> {lbl}"
            )

    # 5. Optional Sujet-Finance-Instruct-177k (Apache-2.0, strict held-out filter)
    if args.include_sujet:
        ds_sujet = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train")
        for row in ds_sujet:
            user_p = (row.get("user_prompt") or row.get("inputs") or "").strip()
            ans = (row.get("answer") or "").strip()
            if not user_p or not ans:
                continue
            if _norm_hash(user_p) in held_out_hashes:
                continue
            raw_train_docs.append(f"<|user|> {user_p} <|assistant|> {ans}")

    train_docs, val_docs, stats = clean_and_split_documents(
        raw_train_docs, val_ratio=0.02, min_chars=25, seed=42
    )
    print("CORPUS_STATS:", json.dumps(stats))

    tok = NusaTokenizer.train_from_iterator(train_docs, vocab_size=args.vocab_size, min_frequency=2)
    tok_path = tok_dir / "tokenizer.json"
    tok.save(tok_path)
    print("TOKENIZER_SAVED:", tok_path, "vocab_size=", tok.vocab_size)

    shards_dir = root / "data" / "shards"
    n_train_tok = shard_documents(train_docs, tok, shards_dir / "train.bin")
    n_val_tok = shard_documents(val_docs, tok, shards_dir / "val.bin")
    print(f"SHARDS_READY: train_tokens={n_train_tok:,} val_tokens={n_val_tok:,}")


if __name__ == "__main__":
    main()
