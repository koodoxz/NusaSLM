"""Tests for REQ-SLM-005 (SFT Assistant-Only Masking) and REQ-SLM-006 (Perplexity & Eval)."""

import math
import torch

from nusaslm.eval.metrics import compute_perplexity, generate_greedy
from nusaslm.model.config import ModelConfig
from nusaslm.model.transformer import NusaTransformer
from nusaslm.tokenizer.bpe import NusaTokenizer
from nusaslm.train.sft import build_sft_example


def test_sft_loss_masking_hides_prompt_tokens():
    corpus = [
        "<|user|> Classify sentiment: Gold drops on hawkish Fed. <|assistant|> negative <|eos|>",
        "<|user|> Classify sentiment: CPI cools below forecast. <|assistant|> positive <|eos|>",
    ] * 10
    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=320, min_frequency=1)

    x, y = build_sft_example(
        tok,
        prompt="Classify sentiment: Gold drops on hawkish Fed.",
        answer="negative",
        context_length=64,
    )
    assert x.shape == (64,) and y.shape == (64,)
    # Prompt tokens must be masked with -100, answer tokens must have valid target IDs >= 0
    assert (y == -100).sum().item() > 5
    assert (y >= 0).sum().item() >= 2
    assert tok.eos_id in y.tolist()


def test_perplexity_and_greedy_generation():
    cfg = ModelConfig(
        vocab_size=128, context_length=32, d_model=64,
        n_layers=2, n_heads=4, n_kv_heads=2, d_ff=192,
    )
    model = NusaTransformer(cfg)
    batches = [(torch.randint(0, 128, (2, 16)), torch.randint(0, 128, (2, 16))) for _ in range(3)]
    res = compute_perplexity(model, batches, device="cpu")
    assert res["val_loss"] > 0.0
    assert math.isclose(res["perplexity"], math.exp(res["val_loss"]), rel_tol=1e-4)

    out_ids = generate_greedy(model, [1, 5, 9], max_new_tokens=6, eos_id=2, device="cpu")
    assert len(out_ids) >= 3 and len(out_ids) <= 9
