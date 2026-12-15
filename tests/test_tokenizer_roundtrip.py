"""Tests for REQ-SLM-002: From-Scratch Byte-Level BPE Tokenizer."""

from pathlib import Path
from nusaslm.tokenizer.bpe import NusaTokenizer, SPECIAL_TOKENS


def test_train_and_roundtrip_bilingual_financial_text(tmp_path: Path):
    corpus = [
        "US PPI rilis pukul 20:30 WIB dengan volatilitas XAUUSD $3,737.87 dan batas P90 di $3,848.09.",
        "Core CPI naik +0.3% MoM memicu whipsaw 72.7% pada sesi New York.",
        "Regime: BEARISH_DRIFT | spread_defense=true | risk_pct=1.25%",
        "Harga emas sempat turun -$157.00 sebelum memantul ke 3737.",
    ] * 15

    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=512, min_frequency=1)
    assert tok.vocab_size > len(SPECIAL_TOKENS)
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = NusaTokenizer.load(save_path)

    for s in corpus[:4]:
        ids = loaded.encode(s, add_bos=True, add_eos=True)
        assert ids[0] == loaded.bos_id
        assert ids[-1] == loaded.eos_id
        decoded = loaded.decode(ids, skip_special_tokens=True)
        assert decoded == s


def test_digit_splitting_and_special_tokens():
    corpus = ["XAUUSD 3802 3737.87 +0.25% -157.00 USD CPI PPI"] * 20
    tok = NusaTokenizer.train_from_iterator(corpus, vocab_size=512, min_frequency=1)

    for sp in SPECIAL_TOKENS:
        assert tok.token_to_id(sp) is not None

    # Individual digits must never merge into multi-digit tokens
    ids = tok.encode("3802", add_bos=False, add_eos=False)
    pieces = [tok.id_to_token(i) for i in ids]
    assert len(pieces) == 4, f"Expected 4 individual digit tokens for '3802', got {pieces}"
    assert tok.decode(ids, skip_special_tokens=True) == "3802"
