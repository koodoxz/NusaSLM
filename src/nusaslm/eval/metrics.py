"""REQ-SLM-006: Perplexity evaluation and greedy autoregressive generation."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def compute_perplexity(
    model: nn.Module,
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    device: str = "cpu",
) -> Dict[str, float]:
    """Compute mean cross-entropy loss and perplexity over evaluation batches."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in batches:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, targets=y)
        if loss is not None:
            total_loss += float(loss.item())
            n_batches += 1
    mean_loss = total_loss / max(1, n_batches)
    return {"val_loss": mean_loss, "perplexity": math.exp(min(20.0, mean_loss))}


@torch.no_grad()
def generate_greedy(
    model: nn.Module,
    prompt_ids: List[int],
    max_new_tokens: int,
    eos_id: Optional[int] = None,
    device: str = "cpu",
) -> List[int]:
    """Generate tokens greedily up to max_new_tokens or eos_id."""
    model.eval()
    ctx = model.cfg.context_length
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = ids[-ctx:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
    return ids
