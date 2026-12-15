"""Tests for REQ-SLM-004: Deterministic Pre-Training Engine & Overfit Gate."""

from pathlib import Path
import pytest
import torch

from nusaslm.model.config import ModelConfig
from nusaslm.model.transformer import NusaTransformer
from nusaslm.train.trainer import TrainConfig, get_lr, train_step, run_overfit_sanity, save_checkpoint, load_checkpoint


def _tiny_model() -> NusaTransformer:
    cfg = ModelConfig(
        vocab_size=128,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=192,
        tie_embeddings=True,
    )
    torch.manual_seed(42)
    return NusaTransformer(cfg)


def test_cosine_lr_schedule_warmup_and_decay():
    cfg = TrainConfig(max_steps=100, warmup_steps=10, lr=1e-3, min_lr=1e-4)
    assert get_lr(0, cfg) == pytest.approx(1e-4)  # step 0 -> warmup 1/10 of lr
    assert get_lr(9, cfg) == pytest.approx(1e-3)
    assert get_lr(99, cfg) <= 1.05e-4
    assert get_lr(50, cfg) > 1e-4 and get_lr(50, cfg) < 1e-3


def test_single_batch_overfit_gate():
    model = _tiny_model()
    x = torch.randint(0, 128, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = 0

    losses = run_overfit_sanity(model, x, y, steps=180, lr=3e-3, device="cpu")
    assert losses[0] > 4.0
    assert losses[-1] < 0.05, f"Failed overfit gate: final loss={losses[-1]}"


def test_checkpoint_save_and_resume_determinism(tmp_path: Path):
    model = _tiny_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    train_step(model, opt, x, y, grad_clip=1.0, use_amp=False)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_path, model, opt, step=5, val_loss=2.5)

    model2 = _tiny_model()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    meta = load_checkpoint(ckpt_path, model2, opt2)
    assert meta["step"] == 5
    assert meta["val_loss"] == pytest.approx(2.5)
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_nan_loss_circuit_breaker():
    model = _tiny_model()
    with torch.no_grad():
        model.tok_embeddings.weight.fill_(float("nan"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        train_step(model, opt, x, y, grad_clip=1.0, use_amp=False)
