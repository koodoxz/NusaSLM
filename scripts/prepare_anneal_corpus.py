"""Option B (REQ-SLM-014): Dense Financial Domain Annealing corpus builder for NusaSLM-Medium (0.5B).

Uses the EXISTING tokenizer.json (never retrains vocab) and builds contiguous uint16
anneal_train.bin / anneal_val.bin shards with SHA-256 held-out eval leak protection.

Verified non-gated Hugging Face sources:
  1. FinLang/investopedia-instruction-tuning-dataset (prose Context + QA definitions)
  2. Jackrong/financial-economics-reasoning (English problem/answer explanations)
  3. BAAI/IndustryCorpus2_finance_economics (streamed finance/economics pre-train prose)
  4. HuggingFaceFW/fineweb-edu (sample-10BT replay mix to prevent catastrophic forgetting)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, List, Set

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
TITLE_TAG_RE = re.compile(r"</?title>", re.IGNORECASE)


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def strip_title_tags(title: str) -> str:
    return TITLE_TAG_RE.sub("", title or "").strip()


def load_held_out_hashes(eval_dir: Path) -> Set[str]:
    hashes: Set[str] = set()
    for name in ("twitter_fin_val.jsonl", "topic_val.jsonl", "phrasebank_val.jsonl"):
        p = eval_dir / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = (row.get("text") or "").strip()
            if txt:
                hashes.add(norm_hash(txt))
    return hashes


def format_investopedia_docs(row: dict, held_out: Set[str]) -> List[str]:
    docs: List[str] = []
    title = strip_title_tags(str(row.get("Title") or ""))
    context = (row.get("Context") or "").strip()
    question = (row.get("Question") or "").strip()
    answer = (row.get("Answer") or "").strip()

    if context and len(context) >= 80:
        prose = f"{title}\n\n{context}".strip() if title else context
        if norm_hash(prose) not in held_out and norm_hash(context) not in held_out:
            docs.append(prose)

    if question and answer and len(answer) >= 40:
        if norm_hash(question) not in held_out:
            docs.append(f"<|user|> {question} <|assistant|> {answer}")

    return docs


def format_fin_econ_doc(row: dict, held_out: Set[str]) -> str | None:
    lang = str(row.get("language") or "en").strip().lower()
    if lang and lang != "en":
        return None
    problem = (row.get("problem") or "").strip()
    answer = (row.get("answer") or "").strip()
    if not problem or not answer or len(answer) < 80:
        return None
    if norm_hash(problem) in held_out:
        return None
    return f"{problem}\n\n{answer}"


def _write_docs_to_shards(
    docs: Iterable[str],
    tok,
    f_tr,
    f_va,
    token_budget: int,
    val_every: int,
    doc_idx_start: int = 0,
) -> tuple[int, int, int]:
    tr_toks = 0
    va_toks = 0
    doc_idx = doc_idx_start
    for doc in docs:
        if tr_toks + va_toks >= token_budget:
            break
        ids = tok.encode(doc, add_bos=True, add_eos=True)
        if not ids:
            continue
        arr = np.asarray(ids, dtype=np.uint16)
        if doc_idx % val_every == 0:
            f_va.write(arr.tobytes())
            va_toks += len(ids)
        else:
            f_tr.write(arr.tobytes())
            tr_toks += len(ids)
        doc_idx += 1
    return tr_toks, va_toks, doc_idx


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Option B dense financial annealing shards (uint16)")
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--tokenizer", required=True, help="Existing tokenizer.json from pre-training")
    p.add_argument("--out-dir", required=True, help="Output dir for anneal_train.bin & anneal_val.bin")
    p.add_argument("--max-industry-tokens", type=int, default=80_000_000)
    p.add_argument("--max-replay-tokens", type=int, default=45_000_000)
    p.add_argument("--val-every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    from datasets import load_dataset
    from nusaslm.tokenizer import NusaTokenizer

    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    held_out = load_held_out_hashes(root / "data" / "eval")
    print(f"HELD_OUT_HASHES={len(held_out)}", flush=True)

    tok = NusaTokenizer.load(args.tokenizer)
    print(f"TOKENIZER_LOADED: {args.tokenizer} (vocab={tok.vocab_size})", flush=True)

    train_bin = out_dir / "anneal_train.bin"
    val_bin = out_dir / "anneal_val.bin"
    total_tr = 0
    total_va = 0
    doc_idx = 0

    with train_bin.open("wb") as f_tr, val_bin.open("wb") as f_va:
        # 1. Investopedia encyclopedic prose + QA definitions
        ds_inv = load_dataset("FinLang/investopedia-instruction-tuning-dataset", split="train")
        inv_docs = (doc for row in ds_inv for doc in format_investopedia_docs(row, held_out))
        tr_t, va_t, doc_idx = _write_docs_to_shards(
            inv_docs, tok, f_tr, f_va, 60_000_000, args.val_every, doc_idx
        )
        total_tr += tr_t
        total_va += va_t
        print(f"INVESTOPEDIA_DONE: train={tr_t:,} val={va_t:,}", flush=True)

        # 2. Financial & economics reasoning (English only)
        ds_fe = load_dataset("Jackrong/financial-economics-reasoning", split="train", streaming=True)
        fe_docs = (d for row in ds_fe if (d := format_fin_econ_doc(row, held_out)) is not None)
        tr_t, va_t, doc_idx = _write_docs_to_shards(
            fe_docs, tok, f_tr, f_va, 40_000_000, args.val_every, doc_idx
        )
        total_tr += tr_t
        total_va += va_t
        print(f"FIN_ECON_DONE: train={tr_t:,} val={va_t:,}", flush=True)

        # 3. Streamed BAAI IndustryCorpus2 finance/economics prose
        try:
            ds_ind = load_dataset("BAAI/IndustryCorpus2_finance_economics", split="train", streaming=True)

            def _ind_docs():
                for row in ds_ind:
                    txt = (row.get("text") or "").strip()
                    if len(txt) >= 160 and norm_hash(txt) not in held_out:
                        yield txt

            tr_t, va_t, doc_idx = _write_docs_to_shards(
                _ind_docs(), tok, f_tr, f_va, args.max_industry_tokens, args.val_every, doc_idx
            )
            total_tr += tr_t
            total_va += va_t
            print(f"INDUSTRY_FIN_DONE: train={tr_t:,} val={va_t:,}", flush=True)
        except Exception as exc:
            print(f"INDUSTRY_FIN_SKIPPED: {exc}", flush=True)

        # 4. General English replay mix (FineWeb-Edu) to prevent forgetting
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

        def _fw_docs():
            for row in ds_fw:
                txt = (row.get("text") or "").strip()
                if len(txt) >= 120:
                    yield txt

        tr_t, va_t, doc_idx = _write_docs_to_shards(
            _fw_docs(), tok, f_tr, f_va, args.max_replay_tokens, args.val_every, doc_idx
        )
        total_tr += tr_t
        total_va += va_t
        print(f"REPLAY_FW_DONE: train={tr_t:,} val={va_t:,}", flush=True)

    print(
        f"ANNEAL_SHARDS_READY: train_tokens={total_tr:,} val_tokens={total_va:,} docs={doc_idx:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
