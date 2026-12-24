"""Offline unit tests for Option B Domain Annealing prep (REQ-SLM-014)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_anneal_corpus", ROOT / "scripts" / "prepare_anneal_corpus.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MOD)


def test_strip_title_tags_removes_markup():
    assert MOD.strip_title_tags("<title>Inflation: Definition & Causes</title>") == "Inflation: Definition & Causes"


def test_format_investopedia_emits_prose_and_qa_and_filters_held_out():
    row = {
        "Title": "<title>Return on Investment (ROI)</title>",
        "Context": "Return on investment (ROI) is a performance measure used to evaluate the efficiency or profitability of an investment.",
        "Question": "What does Return on Investment measure?",
        "Answer": "Return on Investment measures the efficiency or profitability of an investment relative to its cost.",
    }
    docs = MOD.format_investopedia_docs(row, set())
    assert len(docs) == 2
    assert docs[0].startswith("Return on Investment (ROI)\n\n")
    assert docs[1].startswith("<|user|> What does Return on Investment measure? <|assistant|> ")

    held = {MOD.norm_hash(row["Question"])}
    docs_filtered = MOD.format_investopedia_docs(row, held)
    assert len(docs_filtered) == 1
    assert not docs_filtered[0].startswith("<|user|>")


def test_format_fin_econ_doc_keeps_english_only():
    en_row = {
        "language": "en",
        "problem": "How does central bank tightening affect inflation?",
        "answer": "Higher policy rates raise borrowing costs, cool aggregate demand, and gradually lower inflationary pressure across goods and labor markets.",
    }
    zh_row = {
        "language": "zh",
        "problem": "央行加息如何影响通货膨胀？",
        "answer": "提高利率会增加借贷成本，从而抑制总需求并逐步降低通胀压力。",
    }
    assert MOD.format_fin_econ_doc(en_row, set()) is not None
    assert MOD.format_fin_econ_doc(zh_row, set()) is None
    assert MOD.format_fin_econ_doc(en_row, {MOD.norm_hash(en_row["problem"])}) is None


def test_train_pretrain_exposes_init_weights_flag():
    src = (ROOT / "scripts" / "train_pretrain.py").read_text(encoding="utf-8")
    assert "--init-weights" in src
    assert "--min-lr-ratio" in src
