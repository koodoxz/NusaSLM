"""Stage 2 (REQ-SLM-012): Streaming FineWeb-Edu + Financial corpus sharder for NusaSLM-Medium (0.5B)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Set

import numpy as np
from datasets import load_dataset

from nusaslm.tokenizer import NusaTokenizer

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
LABEL_MAP = {0: "bearish", 1: "bullish", 2: "neutral"}


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _write_held_out_evals(eval_dir: Path) -> Set[str]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    held_out: Set[str] = set()

    ds_tw_val = load_dataset("zeroshot/twitter-financial-news-sentiment", split="validation")
    with (eval_dir / "twitter_fin_val.jsonl").open("w", encoding="utf-8") as f:
        for row in ds_tw_val:
            txt = (row.get("text") or "").strip()
            if txt:
                held_out.add(_norm_hash(txt))
                f.write(json.dumps({"text": txt, "label": LABEL_MAP[int(row["label"])]}) + "\n")

    ds_topic_val = load_dataset("zeroshot/twitter-financial-news-topic", split="validation")
    with (eval_dir / "topic_val.jsonl").open("w", encoding="utf-8") as f:
        for row in ds_topic_val:
            txt = (row.get("text") or "").strip()
            if txt:
                held_out.add(_norm_hash(txt))
                f.write(json.dumps({"text": txt, "label": int(row["label"])}) + "\n")

    pb_val = eval_dir / "phrasebank_val.jsonl"
    if pb_val.exists():
        for line in pb_val.read_text(encoding="utf-8").splitlines():
            if line.strip():
                held_out.add(_norm_hash(json.loads(line).get("text", "")))

    return held_out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build streaming FineWeb-Edu + Financial uint16 shards for 0.5B")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--out-dir", required=True, help="Directory to store tokenizer.json, train.bin, val.bin")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--max-fineweb-tokens", type=int, default=800_000_000, help="Target FineWeb-Edu tokens (streaming)")
    p.add_argument("--tokenizer-sample-docs", type=int, default=60000)
    p.add_argument("--val-every", type=int, default=50, help="Send 1 in N docs to val.bin")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    held_out = _write_held_out_evals(root / "data" / "eval")
    print(f"HELD_OUT_HASHES={len(held_out)}", flush=True)

    # 1. Gather financial domain docs (train splits only, SHA-256 filtered)
    fin_docs: list[str] = []
    ds_alpaca = load_dataset("gbharti/finance-alpaca", split="train")
    for row in ds_alpaca:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        if prompt and out and _norm_hash(prompt) not in held_out:
            fin_docs.append(f"<|user|> {prompt} <|assistant|> {out}")

    ds_tw_tr = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    for row in ds_tw_tr:
        txt = (row.get("text") or "").strip()
        if txt and _norm_hash(txt) not in held_out:
            lbl = LABEL_MAP.get(int(row["label"]), "neutral")
            fin_docs.append(
                f"<|user|> Classify financial sentiment (bearish, bullish, neutral): {txt} <|assistant|> {lbl}"
            )

    ds_sujet = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train")
    for row in ds_sujet:
        user_p = (row.get("user_prompt") or row.get("inputs") or "").strip()
        ans = (row.get("answer") or "").strip()
        if user_p and ans and _norm_hash(user_p) not in held_out:
            fin_docs.append(f"<|user|> {user_p} <|assistant|> {ans}")

    print(f"FIN_DOCS={len(fin_docs):,}", flush=True)

    # 2. Train tokenizer on balanced sample (financial + streamed FineWeb-Edu sample)
    tok_samples = fin_docs[: args.tokenizer_sample_docs // 2]
    fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_tok_sample_docs = []
    for i, row in enumerate(fw_stream):
        if i >= args.tokenizer_sample_docs // 2:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 100:
            fw_tok_sample_docs.append(txt)
    tok_samples.extend(fw_tok_sample_docs)

    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        tok = NusaTokenizer.load(tok_path)
        print(f"TOKENIZER_LOADED: {tok_path} (vocab={tok.vocab_size})", flush=True)
    else:
        tok = NusaTokenizer.train_from_iterator(tok_samples, vocab_size=args.vocab_size, min_frequency=2)
        tok.save(tok_path)
        print(f"TOKENIZER_SAVED: {tok_path} (vocab={tok.vocab_size})", flush=True)

    # 3. Stream encode directly to contiguous uint16 train.bin & val.bin (low RAM footprint)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    train_tokens = 0
    val_tokens = 0
    fw_tokens = 0
    doc_idx = 0

    with train_bin.open("wb") as f_tr, val_bin.open("wb") as f_va:
        for doc in fin_docs:
            ids = tok.encode(doc, add_bos=True, add_eos=True)
            arr = np.asarray(ids, dtype=np.uint16)
            if doc_idx % args.val_every == 0:
                f_va.write(arr.tobytes())
                val_tokens += len(ids)
            else:
                f_tr.write(arr.tobytes())
                train_tokens += len(ids)
            doc_idx += 1

        fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in fw_stream:
            if fw_tokens >= args.max_fineweb_tokens:
                break
            txt = (row.get("text") or "").strip()
            if len(txt) < 120:
                continue
            ids = tok.encode(txt, add_bos=True, add_eos=True)
            arr = np.asarray(ids, dtype=np.uint16)
            if doc_idx % args.val_every == 0:
                f_va.write(arr.tobytes())
                val_tokens += len(ids)
            else:
                f_tr.write(arr.tobytes())
                train_tokens += len(ids)
            fw_tokens += len(ids)
            doc_idx += 1
            if doc_idx % 50000 == 0:
                print(f"STREAMING docs={doc_idx:,} fw_tokens={fw_tokens:,} train_tokens={train_tokens:,}", flush=True)

    print(
        f"SHARDS_READY_500M: train_tokens={train_tokens:,} val_tokens={val_tokens:,} fw_tokens={fw_tokens:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
