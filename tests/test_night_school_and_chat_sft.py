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


def test_chat_sft_error_truncation_and_exact_fit():
    import pytest
    from nusaslm.train.sft import build_chat_sft_example

    corpus = ["<|user|> Hello world alpha beta <|assistant|> Reply gamma delta <|eos|>"] * 10
    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=300, min_frequency=1)

    with pytest.raises(ValueError, match="at least one"):
        build_chat_sft_example(tok, turns=[], context_length=32)

    # Truncation branch (len(full_ids) > context_length + 1)
    x_trunc, y_trunc = build_chat_sft_example(
        tok,
        turns=[("Hello world alpha beta " * 10, "Reply gamma delta " * 10)],
        context_length=16,
    )
    assert x_trunc.shape == (16,) and y_trunc.shape == (16,)

    # Exact fit branch (len(full_ids) == context_length + 1)
    prompt_ids = tok.encode("<|user|> Hello <|assistant|> ", add_bos=True, add_eos=False)
    ans_ids = tok.encode("Reply", add_bos=False, add_eos=True)
    exact_ctx = len(prompt_ids) + len(ans_ids) - 1
    x_exact, y_exact = build_chat_sft_example(tok, turns=[("Hello", "Reply")], context_length=exact_ctx)
    assert x_exact.shape == (exact_ctx,) and y_exact.shape == (exact_ctx,)


def test_night_school_edge_branches_and_nusatilik_gate(tmp_path: Path, monkeypatch):
    import pytest
    import subprocess
    from nusaslm.night_school import (
        NightSchoolStore,
        format_job_prompt,
        is_valid_answer,
        verify_gguf_with_nusatilik,
    )

    with pytest.raises(ValueError, match="Unknown job"):
        format_job_prompt("unknown_job", "hi")

    assert not is_valid_answer("unknown_job", "hi", {"x": 1})
    assert not is_valid_answer("sentiment", "hi", None)
    assert not is_valid_answer("sentiment", "hi", {"wrong": "bullish"})
    assert is_valid_answer("priority", "CPI surprise", {"priority": "high"})
    assert not is_valid_answer("priority", "CPI surprise", {"priority": "urgent"})
    assert not is_valid_answer("extract", "XAUUSD 3690", {"asset": "", "value": "3690"})
    assert is_valid_answer("brief", "CPI rose", {"brief": "CPI came in hotter than expected."})
    assert not is_valid_answer("brief", "CPI rose", {"brief": "short"})

    with pytest.raises(ValueError, match="held_out_every"):
        NightSchoolStore(tmp_path / "bad.db", held_out_every=1)

    store = NightSchoolStore(tmp_path / "edge.db", held_out_every=2)
    with pytest.raises(ValueError, match="Unknown job"):
        store.get_owner("unknown_job")
    with pytest.raises(ValueError, match="owner must be"):
        store.set_owner("priority", "cloud")
    with pytest.raises(ValueError, match="Unknown job"):
        store.evaluate_job_exam("unknown_job", lambda j, t: {})

    # Insufficient exam rows
    insuff = store.evaluate_job_exam("priority", lambda j, t: {"priority": "high"}, min_exam=2)
    assert insuff["passed"] is False and insuff["reason"] == "insufficient_exam_rows"

    # Log 4 rows -> 2 held_out rows; student gets 0/2 -> fails exam and stays teacher
    for i in range(4):
        store.log_interaction("priority", f"News {i}", "teacher", {"priority": "high"}, valid=True)
    failed_exam = store.evaluate_job_exam("priority", lambda j, t: {"priority": "low"}, pass_mark=0.9, min_exam=2)
    assert failed_exam["passed"] is False
    assert failed_exam["accuracy"] == 0.0
    assert store.get_owner("priority") == "teacher"

    # verify_gguf_with_nusatilik: missing binary vs present binary
    monkeypatch.setattr("nusaslm.night_school.shutil.which", lambda _: None)
    no_bin = verify_gguf_with_nusatilik(tmp_path / "dummy.gguf")
    assert no_bin["checked"] is False and no_bin["passed"] is True

    monkeypatch.setattr(
        "nusaslm.night_school.subprocess.run",
        lambda *a, **kw: subprocess.CompletedProcess(args=a[0], returncode=0, stdout="[PASS] ok", stderr=""),
    )
    ok_bin = verify_gguf_with_nusatilik(tmp_path / "dummy.gguf", nusatilik_bin="nusatilik")
    assert ok_bin["checked"] is True and ok_bin["passed"] is True and ok_bin["returncode"] == 0


def test_sample_balanced_sujet_conversations_caps_and_filters():
    import hashlib
    from nusaslm.train.sft import sample_balanced_sujet_conversations

    held_out_text = "leakage sentence"
    held_out_hash = hashlib.sha256(held_out_text.encode("utf-8")).hexdigest()

    rows = [
        {"user_prompt": held_out_text, "answer": "neutral", "task_type": "sentiment_analysis", "conversation_id": None},
        {"user_prompt": "Short context?", "answer": "yes", "task_type": "qa_with_context", "conversation_id": None},
        {"user_prompt": "A" * 130, "answer": "long answer", "task_type": "qa_with_context", "conversation_id": None},
        {"user_prompt": "", "answer": "empty", "task_type": "qa", "conversation_id": None},
        {"user_prompt": "What is CPI?", "answer": "Consumer Price Index.", "task_type": "qa", "conversation_id": None},
        {"user_prompt": "What is GDP?", "answer": "Gross Domestic Product.", "task_type": "qa", "conversation_id": None},
        {"user_prompt": "Turn 1?", "answer": "Ans 1.", "task_type": "qa_conversation", "conversation_id": "c1"},
        {"user_prompt": "Turn 2?", "answer": "Ans 2.", "task_type": "qa_conversation", "conversation_id": "c1"},
        {"user_prompt": "Sent 1", "answer": "positive", "task_type": "sentiment_analysis", "conversation_id": None},
        {"user_prompt": "Sent 2", "answer": "negative", "task_type": "sentiment_analysis", "conversation_id": None},
    ]

    convs = sample_balanced_sujet_conversations(
        rows,
        held_out_hashes={held_out_hash},
        task_caps={"qa": 1, "sentiment_analysis": 1, "qa_with_context": 1, "qa_conversation": 2},
        seed=42,
    )
    # 1 qa (capped), 1 sentiment (capped), 1 long qa_with_context (short filtered), 1 multi-turn conversation (2 turns)
    assert len(convs) == 4
    multi = [c for c in convs if len(c) == 2]
    assert len(multi) == 1 and multi[0] == [("Turn 1?", "Ans 1."), ("Turn 2?", "Ans 2.")]


def test_sujet_sampling_shuffles_across_tasks_and_qa_focused_caps():
    from nusaslm.train import QA_FOCUSED_SUJET_CAPS
    from nusaslm.train.sft import sample_balanced_sujet_conversations

    # Verify QA-focused caps heavily prioritize generative QA over short classification labels
    qa_total = (
        QA_FOCUSED_SUJET_CAPS["qa"]
        + QA_FOCUSED_SUJET_CAPS["qa_conversation"]
        + QA_FOCUSED_SUJET_CAPS["qa_with_context"]
    )
    all_total = sum(QA_FOCUSED_SUJET_CAPS.values())
    assert qa_total / all_total >= 0.80
    assert QA_FOCUSED_SUJET_CAPS["sentiment_analysis"] <= 4000

    # Verify final sampled list is shuffled across tasks (not grouped by insertion order)
    rows = []
    for i in range(40):
        rows.append({"user_prompt": f"Sent {i}", "answer": "neutral", "task_type": "sentiment_analysis", "conversation_id": None})
    for i in range(40):
        rows.append({"user_prompt": f"QA question {i}?", "answer": f"Detailed answer {i}.", "task_type": "qa", "conversation_id": None})

    convs = sample_balanced_sujet_conversations(
        rows,
        held_out_hashes=set(),
        task_caps={"sentiment_analysis": 40, "qa": 40},
        seed=7,
    )
    assert len(convs) == 80
    first_half_prompts = [c[0][0] for c in convs[:40]]
    assert any("Sent " in p for p in first_half_prompts)
    assert any(p.startswith("QA question ") for p in first_half_prompts)


def test_normalize_sujet_tasks_and_parse_inline_conversations():
    from nusaslm.train import parse_inline_conversation
    from nusaslm.train.sft import sample_balanced_sujet_conversations

    # 1. Inline User:/Assistant: transcript parses into native multi-turn tuples (cleaning extra ':')
    inline_prompt = (
        "User:: Apple Inc. revenue last year\n"
        "Assistant:: Apple generated $365B.\n"
        "User: What are its main sources?"
    )
    turns = parse_inline_conversation(inline_prompt, "iPhone, Services, Mac, and Wearables.")
    assert turns == [
        ("Apple Inc. revenue last year", "Apple generated $365B."),
        ("What are its main sources?", "iPhone, Services, Mac, and Wearables."),
    ]

    # Fallback when no valid User: turn exists -> single turn
    fallback = parse_inline_conversation("Plain follow-up question?", "Plain answer.")
    assert fallback == [("Plain follow-up question?", "Plain answer.")]

    # Malformed empty segment inside User:/Assistant: is skipped safely
    partial = parse_inline_conversation("User:   \nAssistant: ignored\nUser: Real Q?", "Real A.")
    assert partial == [("Real Q?", "Real A.")]

    # 2. Sujet task normalization:
    # - bare sentiment_analysis gets explicit Classify instruction (preventing bare-text -> 'neutral' collapse)
    # - already-prefixed sentiment_analysis & topic_classification are not double-prefixed
    # - bare topic_classification gets explicit Classify financial topic instruction
    # - 'Question:\n' stripped from qa; 'Request:\n' stripped from qa_with_context
    # - duplicate normalized prompts are deduplicated
    rows = [
        {"user_prompt": "Company plans steady growth.", "answer": "neutral", "task_type": "sentiment_analysis", "conversation_id": None},
        {"user_prompt": "Classify sentiment: Stocks surge.", "answer": "positive", "task_type": "sentiment_analysis", "conversation_id": None},
        {"user_prompt": "Thursday analyst calls: AAPL, AMZN", "answer": "Analyst Update", "task_type": "topic_classification", "conversation_id": None},
        {"user_prompt": "Classify topic: Fed minutes", "answer": "Macro", "task_type": "topic_classification", "conversation_id": None},
        {"user_prompt": "Question:\nWhat is inflation?", "answer": "Rising general price level.", "task_type": "qa", "conversation_id": None},
        {"user_prompt": "What is inflation?", "answer": "Duplicate without prefix.", "task_type": "qa", "conversation_id": None},
        {"user_prompt": "Request:\nExplain bond yields.\n\nContext:\n" + ("Bond market data. " * 8), "answer": "Yield moves inversely to price.", "task_type": "qa_with_context", "conversation_id": None},
        {"user_prompt": inline_prompt, "answer": "iPhone, Services, Mac, and Wearables.", "task_type": "qa_conversation", "conversation_id": None},
    ]

    convs = sample_balanced_sujet_conversations(rows, held_out_hashes=set(), seed=42)
    flat_first = {c[0][0]: c for c in convs}

    assert "Classify financial sentiment (positive, negative, neutral): Company plans steady growth." in flat_first
    assert "Classify sentiment: Stocks surge." in flat_first
    assert "Classify financial topic: Thursday analyst calls: AAPL, AMZN" in flat_first
    assert "Classify topic: Fed minutes" in flat_first
    assert "What is inflation?" in flat_first
    assert not any(p.startswith("Question:") for p in flat_first)
    assert any(p.startswith("Explain bond yields.") for p in flat_first)
    assert flat_first["Apple Inc. revenue last year"] == turns
    # Duplicate 'What is inflation?' was deduplicated -> 7 unique conversations, not 8
    assert len(convs) == 7
