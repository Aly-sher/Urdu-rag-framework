"""Tokenizer training and fertility measurement.

Reminder: a NEW tokenizer means NEW token ids. Pretrained embeddings do not transfer by index; see core/embedding_init.py.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)


def train_bpe(corpus_files: Sequence[str | Path], vocab_size: int = 32000, byte_level: bool = True,
              special_tokens: Sequence[str] = ("<pad>", "<unk>", "<s>", "</s>")):
    """Train a BPE tokenizer on Urdu text. Returns a `tokenizers.Tokenizer`.

    The vocabulary size must be large enough for Urdu: a byte-level vocabulary of ~5k leaves most Urdu words fragmented into
    many pieces. Measure `fertility` and compare with the base model's tokenizer before committing to a size.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    if byte_level:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        initial = pre_tokenizers.ByteLevel.alphabet()
    else:
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        initial = []
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=list(special_tokens), initial_alphabet=initial, show_progress=False)
    tok.train([str(p) for p in corpus_files], trainer)
    return tok


def fertility(encode_tokens, texts: Iterable[str]) -> float:
    """Average tokens per whitespace-separated word. `encode_tokens(text) -> list[str|int]`. Lower is better."""
    words = tokens = 0
    for t in texts:
        words += len(t.split())
        tokens += len(encode_tokens(t))
    return tokens / words if words else float("nan")