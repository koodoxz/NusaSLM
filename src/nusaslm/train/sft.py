"""REQ-SLM-005: Supervised Fine-Tuning (SFT) data builder with assistant-only loss masking."""

from __future__ import annotations

from typing import Tuple
import torch

from nusaslm.tokenizer.bpe import NusaTokenizer


def build_sft_example(
    tokenizer: NusaTokenizer,
    prompt: str,
    answer: str,
    context_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (x, y) tensors where prompt tokens are masked with -100."""
    prompt_str = f"<|user|> {prompt.strip()} <|assistant|> "
    answer_str = f"{answer.strip()}"

    prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
    answer_ids = tokenizer.encode(answer_str, add_bos=False, add_eos=True)
    max_prompt = max(1, context_length + 1 - len(answer_ids))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[:max_prompt]
    full_ids = (prompt_ids + answer_ids)[: context_length + 1]

    # Labels: -100 for prompt tokens, real IDs for answer + eos
    labels = ([-100] * len(prompt_ids) + answer_ids)[: context_length + 1]

    if len(full_ids) < context_length + 1:
        pad_len = (context_length + 1) - len(full_ids)
        full_ids = full_ids + [tokenizer.pad_id] * pad_len
        labels = labels + [-100] * pad_len

    x = torch.tensor(full_ids[:-1], dtype=torch.long)
    y = torch.tensor(labels[1:], dtype=torch.long)
    return x, y
