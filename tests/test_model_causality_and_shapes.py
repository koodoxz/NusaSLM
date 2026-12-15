"""Tests for REQ-SLM-003: Modern Llama-Class Decoder Architecture."""

import pytest
import yaml
import torch
from pathlib import Path
from nusaslm.model.config import ModelConfig
from nusaslm.model.transformer import NusaTransformer


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        context_length=64,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        norm_eps=1e-5,
        rope_theta=10000.0,
        tie_embeddings=True,
        dropout=0.0,
    )


def test_forward_shapes_and_loss():
    cfg = _tiny_cfg()
    model = NusaTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss) and loss.item() > 0.0


def test_causal_mask_invariance():
    """Perturbing tokens at t > k must produce zero change in logits at positions <= k."""
    cfg = _tiny_cfg()
    model = NusaTransformer(cfg)
    model.eval()

    x_a = torch.randint(0, cfg.vocab_size, (1, 16))
    x_b = x_a.clone()
    k = 7
    x_b[0, k + 1:] = (x_b[0, k + 1:] + 13) % cfg.vocab_size

    with torch.no_grad():
        logits_a, _ = model(x_a)
        logits_b, _ = model(x_b)

    diff = (logits_a[:, : k + 1, :] - logits_b[:, : k + 1, :]).abs().max().item()
    assert diff < 1e-5, f"Future token leakage detected! max diff={diff}"


def test_nano_and_small_param_counts_match_trd():
    root = Path(__file__).resolve().parent.parent / "configs"
    nano_raw = yaml.safe_load((root / "nano_35m.yaml").read_text(encoding="utf-8"))
    small_raw = yaml.safe_load((root / "small_88m.yaml").read_text(encoding="utf-8"))

    nano = NusaTransformer(ModelConfig(**nano_raw))
    small = NusaTransformer(ModelConfig(**small_raw))

    assert nano.count_parameters() == 33_563_136
    assert small.count_parameters() == 88_099_584


def test_config_validation_and_untied_mha_edge_branches():
    with pytest.raises(ValueError, match="d_model"):
        ModelConfig(d_model=130, n_heads=4, n_kv_heads=2)
    with pytest.raises(ValueError, match="n_heads"):
        ModelConfig(d_model=128, n_heads=4, n_kv_heads=3)

    # n_rep == 1 (MHA) and tie_embeddings=False
    cfg = ModelConfig(
        vocab_size=128, context_length=16, d_model=64,
        n_layers=1, n_heads=4, n_kv_heads=4, d_ff=128,
        tie_embeddings=False,
    )
    m = NusaTransformer(cfg)
    assert m.count_parameters(unique_only=True) == m.count_parameters(unique_only=False)
    x = torch.randint(0, 128, (1, 8))
    logits, loss = m(x)
    assert logits.shape == (1, 8, 128) and loss is None

    with pytest.raises(ValueError, match="exceeds context_length"):
        m(torch.randint(0, 128, (1, 17)))


def test_gradient_flow_zero_nan():
    cfg = _tiny_cfg()
    model = NusaTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, targets=y)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
