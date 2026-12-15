"""Tests for REQ-SLM-007: Native GGUF v3 Exporter."""

import struct
from pathlib import Path
import torch

from nusaslm.export.to_gguf import export_to_gguf, read_gguf_header
from nusaslm.model.config import ModelConfig
from nusaslm.model.transformer import NusaTransformer
from nusaslm.tokenizer.bpe import NusaTokenizer


def test_export_gguf_valid_header_metadata_and_tensors(tmp_path: Path):
    corpus = [
        "US PPI rilis pukul 20:30 WIB dengan volatilitas XAUUSD $3,737.87.",
        "Core CPI naik +0.3% MoM memicu whipsaw 72.7%.",
    ] * 15
    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=320, min_frequency=1)

    cfg = ModelConfig(
        model_name="nusaslm-test",
        vocab_size=tok.vocab_size,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=192,
        tie_embeddings=True,
    )
    model = NusaTransformer(cfg)

    out_gguf = tmp_path / "nusaslm-test-f16.gguf"
    export_to_gguf(model, tok, out_gguf, dtype="f16")

    assert out_gguf.exists()
    header = read_gguf_header(out_gguf)
    assert header["magic"] == b"GGUF"
    assert header["version"] == 3
    assert header["metadata"]["general.architecture"] == "llama"
    assert header["metadata"]["llama.embedding_length"] == 64
    assert header["metadata"]["llama.block_count"] == 2
    assert header["metadata"]["llama.attention.head_count"] == 4
    assert header["metadata"]["llama.attention.head_count_kv"] == 2
    assert header["metadata"]["tokenizer.ggml.model"] == "gpt2"
    assert len(header["metadata"]["tokenizer.ggml.tokens"]) == tok.vocab_size

    expected_tensors = {
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    }
    assert expected_tensors.issubset(set(header["tensor_names"]))
