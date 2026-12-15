"""REQ-SLM-004: Deterministic pre-training engine with AMP, cosine LR, and NaN guard."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn


@dataclass
class TrainConfig:
    max_steps: int = 1000
    warmup_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    grad_clip: float = 1.0


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    grad_clip: float = 1.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    """Execute one optimizer step with non-finite loss circuit breaker."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    device_type = x.device.type
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        _, loss = model(x, targets=y)

    if loss is None or not torch.isfinite(loss):
        val = loss.item() if loss is not None else float("nan")
        raise RuntimeError(f"Non-finite loss detected: {val}")

    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        if grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    return float(loss.item())


def run_overfit_sanity(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int = 180,
    lr: float = 3e-3,
    device: str = "cpu",
) -> List[float]:
    """Overfit a single static batch to verify gradient flow and optimization."""
    model = model.to(device)
    x = x.to(device)
    y = y.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses: List[float] = []
    for _ in range(steps):
        loss_val = train_step(model, opt, x, y, grad_clip=1.0, use_amp=False)
        losses.append(loss_val)
    return losses


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: Optional[float] = None,
) -> None:
    """Atomically persist model, optimizer, and step metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".pt.tmp")
    payload: Dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "val_loss": val_loss,
    }
    torch.save(payload, tmp)
    os.replace(tmp, target)


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint and return step/val_loss metadata."""
    payload = torch.load(str(path), map_location=map_location, weights_only=True)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return {"step": int(payload["step"]), "val_loss": payload.get("val_loss")}
