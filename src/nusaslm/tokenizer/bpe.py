"""REQ-SLM-002: From-scratch Byte-Level BPE tokenizer with individual digit splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Union

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: List[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
]


class NusaTokenizer:
    """Wrapper around a from-scratch Byte-Level BPE Tokenizer."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id: int = self._tok.token_to_id("<|pad|>")
        self.bos_id: int = self._tok.token_to_id("<|bos|>")
        self.eos_id: int = self._tok.token_to_id("<|eos|>")

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str],
        vocab_size: int = 16384,
        min_frequency: int = 2,
    ) -> "NusaTokenizer":
        """Train a brand-new Byte-Level BPE tokenizer from raw text iterator."""
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Digits(individual_digits=True),
                pre_tokenizers.ByteLevel(add_prefix_space=False),
            ]
        )
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(iterator, trainer=trainer)
        return cls(tok)

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> List[int]:
        """Encode string to token IDs."""
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to string."""
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> Optional[int]:
        return self._tok.token_to_id(token)

    def id_to_token(self, token_id: int) -> Optional[str]:
        return self._tok.id_to_token(token_id)

    def save(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NusaTokenizer":
        return cls(Tokenizer.from_file(str(path)))
