"""Tests for REQ-SLM-012: NusaSLM-Medium (~0.5B) config and parameter count verification."""

from pathlib import Path
import yaml

from nusaslm.model.config import ModelConfig
from nusaslm.model.transformer import NusaTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_medium_500m_config_and_param_count():
    cfg_path = REPO_ROOT / "configs" / "medium_500m.yaml"
    assert cfg_path.exists(), "configs/medium_500m.yaml must exist for Stage 2 0.5B model"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = ModelConfig(**data)
    assert cfg.model_name == "nusaslm-medium-500m"
    assert cfg.vocab_size == 16384
    assert cfg.tie_embeddings is True

    # Build on meta device so unit test uses 0 GB RAM on local machines
    import torch
    with torch.device("meta"):
        model = NusaTransformer(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    assert 480_000_000 <= total_params <= 530_000_000, f"Expected ~0.5B params, got {total_params:,}"
