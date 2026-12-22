"""REQ-SLM-005: Supervised Fine-Tuning (SFT) data builder with assistant-only loss masking."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import torch

from nusaslm.tokenizer.bpe import NusaTokenizer

DEFAULT_SUJET_CAPS: Dict[str, int] = {
    "qa": 25000,
    "qa_conversation": 16000,
    "sentiment_analysis": 8000,
    "qa_with_context": 5000,
    "topic_classification": 6000,
    "yes_no_question": 5000,
    "ner_sentiment_analysis": 962,
}

QA_FOCUSED_SUJET_CAPS: Dict[str, int] = {
    "qa": 30000,
    "qa_conversation": 20000,
    "qa_with_context": 12000,
    "sentiment_analysis": 3000,
    "topic_classification": 2000,
    "yes_no_question": 2000,
    "ner_sentiment_analysis": 500,
}

_TURN_SPLIT_RE = re.compile(r"(?:^|\n)[ \t]*(User|Assistant)[ \t]*:+[ \t]*", re.IGNORECASE)
_QUESTION_PREFIX_RE = re.compile(r"^(?:question|request)\s*:\s*", re.IGNORECASE)


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _clean_turn_text(text: str) -> str:
    return text.lstrip(":").strip()


def parse_inline_conversation(user_prompt: str, final_answer: str) -> List[Tuple[str, str]]:
    """Parse inline 'User: ...\\nAssistant: ...' transcripts into native multi-turn (user, assistant) pairs."""
    clean_ans = _clean_turn_text(final_answer)
    parts = _TURN_SPLIT_RE.split(user_prompt.strip())
    if len(parts) < 3:
        return [(_clean_turn_text(user_prompt), clean_ans)]

    segments: List[Tuple[str, str]] = []
    for i in range(1, len(parts) - 1, 2):
        role = parts[i].lower()
        body = _clean_turn_text(parts[i + 1])
        if body:
            segments.append((role, body))

    turns: List[Tuple[str, str]] = []
    idx = 0
    while idx < len(segments):
        role, body = segments[idx]
        if role == "user":
            if idx + 1 < len(segments) and segments[idx + 1][0] == "assistant":
                turns.append((body, segments[idx + 1][1]))
                idx += 2
            else:
                turns.append((body, clean_ans))
                idx += 1
        else:
            idx += 1
    return turns or [(_clean_turn_text(user_prompt), clean_ans)]


def _normalize_sujet_prompt(task: str, user_p: str) -> str:
    if task == "sentiment_analysis":
        if not user_p.lower().startswith("classify"):
            return f"Classify financial sentiment (positive, negative, neutral): {user_p}"
        return user_p
    if task == "topic_classification":
        if not user_p.lower().startswith("classify"):
            return f"Classify financial topic: {user_p}"
        return user_p
    if task in ("qa", "qa_with_context"):
        return _QUESTION_PREFIX_RE.sub("", user_p).strip()
    return user_p


def sample_balanced_sujet_conversations(
    rows: Iterable[Mapping[str, object]],
    held_out_hashes: Set[str],
    task_caps: Optional[Mapping[str, int]] = None,
    seed: int = 42,
) -> List[List[Tuple[str, str]]]:
    """Sample balanced single/multi-turn conversations across task_type without held-out leakage."""
    caps = dict(DEFAULT_SUJET_CAPS if task_caps is None else task_caps)
    by_task: Dict[str, List[List[Tuple[str, str]]]] = defaultdict(list)
    conv_groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    seen_hashes: Set[str] = set(held_out_hashes)

    for row in rows:
        user_p = str(row.get("user_prompt") or row.get("inputs") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not user_p or not ans:
            continue
        if _norm_hash(user_p) in held_out_hashes:
            continue
        task = str(row.get("task_type") or "qa")
        if task == "qa_with_context" and len(user_p) < 120:
            continue
        cid = row.get("conversation_id")
        if cid is not None and str(cid).strip():
            conv_groups[str(cid)].append((_normalize_sujet_prompt(task, user_p), _clean_turn_text(ans)))
            continue

        if task == "qa_conversation":
            turns = parse_inline_conversation(user_p, ans)
        else:
            turns = [(_normalize_sujet_prompt(task, user_p), _clean_turn_text(ans))]

        first_h = _norm_hash(turns[0][0])
        if first_h in seen_hashes:
            continue
        seen_hashes.add(first_h)
        by_task[task].append(turns)

    if conv_groups:
        by_task["qa_conversation"].extend(conv_groups.values())

    rng = random.Random(seed)
    sampled: List[List[Tuple[str, str]]] = []
    for task, items in by_task.items():
        rng.shuffle(items)
        cap = caps.get(task, 5000)
        sampled.extend(items[:cap])
    rng.shuffle(sampled)
    return sampled


def build_chat_sft_example(
    tokenizer: NusaTokenizer,
    turns: Sequence[Tuple[str, str]],
    context_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (x, y) tensors for multi-turn chat with -100 masking on user/pad tokens."""
    if not turns:
        raise ValueError("turns must contain at least one (prompt, answer) pair")

    full_ids: list[int] = []
    labels: list[int] = []

    for idx, (prompt, answer) in enumerate(turns):
        prompt_str = f"<|user|> {prompt.strip()} <|assistant|> "
        answer_str = f"{answer.strip()}"
        prompt_ids = tokenizer.encode(prompt_str, add_bos=(idx == 0), add_eos=False)
        answer_ids = tokenizer.encode(answer_str, add_bos=False, add_eos=True)
        full_ids.extend(prompt_ids)
        full_ids.extend(answer_ids)
        labels.extend([-100] * len(prompt_ids))
        labels.extend(answer_ids)

    target_len = context_length + 1
    if len(full_ids) > target_len:
        full_ids = full_ids[:target_len]
        labels = labels[:target_len]
    elif len(full_ids) < target_len:
        pad_len = target_len - len(full_ids)
        full_ids.extend([tokenizer.pad_id] * pad_len)
        labels.extend([-100] * pad_len)

    x = torch.tensor(full_ids[:-1], dtype=torch.long)
    y = torch.tensor(labels[1:], dtype=torch.long)
    return x, y


def build_sft_example(
    tokenizer: NusaTokenizer,
    prompt: str,
    answer: str,
    context_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (x, y) tensors where prompt tokens are masked with -100."""
    return build_chat_sft_example(tokenizer, [(prompt, answer)], context_length)
