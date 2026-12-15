"""REQ-SLM-001: Corpus cleaner, SHA-256 deduplicator, leak-free split, and uint16 memmap sharder."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from nusaslm.tokenizer.bpe import NusaTokenizer


def clean_and_split_documents(
    raw_docs: Iterable[str],
    val_ratio: float = 0.02,
    min_chars: int = 20,
    seed: int = 42,
) -> Tuple[List[str], List[str], Dict[str, int]]:
    """Normalize whitespace, filter short docs, deduplicate via SHA-256, and split 0-leak."""
    seen_hashes = set()
    unique_docs: List[str] = []
    too_short = 0
    duplicates = 0

    for doc in raw_docs:
        cleaned = " ".join(doc.strip().split())
        if len(cleaned) < min_chars:
            too_short += 1
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)
        unique_docs.append(cleaned)

    rng = random.Random(seed)
    rng.shuffle(unique_docs)

    n_val = max(1, int(round(len(unique_docs) * val_ratio))) if len(unique_docs) > 1 else 0
    val_docs = unique_docs[:n_val]
    train_docs = unique_docs[n_val:]

    stats = {
        "unique_docs": len(unique_docs),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "too_short_removed": too_short,
        "duplicates_removed": duplicates,
    }
    return train_docs, val_docs, stats


def shard_documents(
    docs: Iterable[str],
    tokenizer: NusaTokenizer,
    out_bin_path: Union[str, Path],
) -> int:
    """Encode documents into a contiguous uint16 binary file."""
    dst = Path(out_bin_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".bin.tmp")

    total_tokens = 0
    with tmp.open("wb") as f:
        for doc in docs:
            ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            arr = np.asarray(ids, dtype=np.uint16)
            f.write(arr.tobytes())
            total_tokens += len(ids)

    tmp.replace(dst)
    return total_tokens


class MemmapTokenDataset(Dataset):
    """Zero-copy uint16 memmap dataset returning (x, y) shifted by 1 token."""

    def __init__(self, bin_path: Union[str, Path], context_length: int) -> None:
        self.bin_path = Path(bin_path)
        self.context_length = context_length
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self._length = max(0, len(self.data) - self.context_length - 1)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.context_length + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
