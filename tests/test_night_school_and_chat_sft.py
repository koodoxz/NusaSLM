"""Red/Green tests for REQ-SLM-009 (Multi-turn Chat SFT) and REQ-SLM-010 (Night-School Router & Exam Gate)."""

from __future__ import annotations

from pathlib import Path
import json
import torch

from nusaslm.tokenizer.bpe import NusaTokenizer


def test_multi_turn_chat_sft_masks_only_non_assistant_tokens():
    from nusaslm.train.sft import build_chat_sft_example

    corpus = [
        "<|user|> What is CPI? <|assistant|> Consumer Price Index measures inflation. <|eos|>",
        "<|user|> How does it affect gold? <|assistant|> Hot CPI often pressures gold lower. <|eos|>",
    ] * 12
    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=400, min_frequency=1)

    turns = [
        ("What is CPI?", "Consumer Price Index measures inflation."),
        ("How does it affect gold?", "Hot CPI often pressures gold lower."),
    ]
    x, y = build_chat_sft_example(tok, turns=turns, context_length=128)
    assert x.shape == (128,) and y.shape == (128,)
    assert (y == -100).sum().item() > 0
    assert (y >= 0).sum().item() > 0
    assert y.tolist().count(tok.eos_id) >= 2


def test_night_school_store_router_and_exam_graduation(tmp_path: Path):
    from nusaslm.night_school import (
        JOBS,
        NightSchoolRouter,
        NightSchoolStore,
        is_valid_answer,
    )

    assert set(JOBS) == {"sentiment", "priority", "extract", "brief"}
    assert is_valid_answer("sentiment", "Gold rises", {"sentiment": "bullish"})
    assert not is_valid_answer("sentiment", "Gold rises", {"sentiment": "invalid_label"})
    assert is_valid_answer("extract", "XAUUSD hit 3690 on CPI", {"asset": "XAUUSD", "value": "3690"})
    assert not is_valid_answer("extract", "XAUUSD hit 3690 on CPI", {"asset": "EURUSD", "value": "9999"})

    db_path = tmp_path / "night_school.db"
    store = NightSchoolStore(db_path, held_out_every=3)

    # Initially no job has graduated -> routes to teacher
    assert store.get_owner("sentiment") == "teacher"

    def teacher_fn(job: str, text: str) -> dict:
        return {"sentiment": "bullish"}

    def student_fn(job: str, text: str) -> dict:
        return {"sentiment": "bullish"}

    router = NightSchoolRouter(store=store, teacher_fn=teacher_fn, student_fn=student_fn)

    # Log 15 good examples -> 10 train (not % 3), 5 held_out (% 3 == 0)
    for i in range(15):
        res = router.handle("sentiment", f"Gold rallies {i} on dovish Fed")
        assert res["owner"] == "teacher"
        assert res["answer"] == {"sentiment": "bullish"}

    train_jsonl = tmp_path / "train.jsonl"
    n_exported = store.export_train_jsonl(train_jsonl)
    assert n_exported == 10
    lines = [json.loads(ln) for ln in train_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 10
    assert "<|user|>" in lines[0]["text"] and "<|assistant|>" in lines[0]["text"]

    # Exam gate with min_exam=5, pass_mark=0.9 -> student gets 100% and graduates!
    exam = store.evaluate_job_exam("sentiment", student_fn, pass_mark=0.9, min_exam=5)
    assert exam["n_exam"] == 5
    assert exam["accuracy"] == 1.0
    assert exam["passed"] is True
    assert store.get_owner("sentiment") == "local"

    # Now router routes sentiment directly to local student
    res2 = router.handle("sentiment", "Gold surges again")
    assert res2["owner"] == "local"
