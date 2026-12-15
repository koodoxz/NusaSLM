"""Tests for REQ-SLM-001: Corpus Cleaner, Leak-Free Split, & uint16 Binary Sharder."""

from pathlib import Path
import numpy as np
import torch

from nusaslm.data.pipeline import clean_and_split_documents, shard_documents, MemmapTokenDataset
from nusaslm.tokenizer.bpe import NusaTokenizer


def test_clean_deduplicate_and_leak_free_split(tmp_path: Path):
    raw_docs = [
        "US PPI rilis pukul 20:30 WIB dengan volatilitas XAUUSD $3,737.87.",
        "US PPI rilis pukul 20:30 WIB dengan volatilitas XAUUSD $3,737.87.",  # exact duplicate
        "short",  # below min_chars
        "Core CPI naik +0.3% MoM memicu whipsaw 72.7% pada sesi New York.",
        "FOMC menaikkan suku bunga +25 bps ke 4.00%-4.25% dengan nada hawkish.",
        "TimeHeist mengunci batas atas P90 di $3,848.09 dan P10 di $3,620.77.",
        "Spread defense mengunci jendela 15 menit sekitar rilis US PPI.",
        "Bearish institutional drift mendominasi horizon 48 jam pasca CPI.",
        "   ",  # whitespace only
    ]

    train_docs, val_docs, stats = clean_and_split_documents(
        raw_docs, val_ratio=0.2, min_chars=20, seed=42
    )
    assert stats["duplicates_removed"] == 1
    assert stats["too_short_removed"] == 2
    assert len(train_docs) + len(val_docs) == 6
    assert len(val_docs) >= 1
    # Zero overlap / leakage between train and val
    assert set(train_docs).isdisjoint(set(val_docs))


def test_shard_uint16_and_memmap_dataset(tmp_path: Path):
    docs = [
        "US PPI rilis pukul 20:30 WIB dengan volatilitas XAUUSD $3,737.87.",
        "Core CPI naik +0.3% MoM memicu whipsaw 72.7% pada sesi New York.",
        "FOMC menaikkan suku bunga +25 bps ke 4.00%-4.25% dengan nada hawkish.",
    ] * 8
    tok = NusaTokenizer.train_from_iterator(docs, vocab_size=320, min_frequency=1)

    bin_path = tmp_path / "train.bin"
    n_tokens = shard_documents(docs, tok, bin_path)
    assert bin_path.exists()
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    assert len(arr) == n_tokens
    assert n_tokens > 100

    ds = MemmapTokenDataset(bin_path, context_length=32)
    assert len(ds) == n_tokens - 32 - 1
    x, y = ds[0]
    assert x.shape == (32,) and y.shape == (32,)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert torch.equal(x[1:], y[:-1])
