"""Initialisation of embeddings for a replaced tokenizer.

Pure numpy functions (unit-tested) plus a thin torch wrapper (not run in CI).

Why this exists: the original code resized the base model's embedding matrix to the new vocabulary size, which keeps the first N
ROWS of the old matrix. Those rows belong to different tokens, so the new tokens started with unrelated vectors. Strategies:
  * 'random'  : N(mean, std) of the old matrix (the proper control).
  * 'mean'    : subword-mean. For each new token, decode its text, tokenize it with the OLD tokenizer and average those old
                embeddings. Simple, widely used, and a real baseline for any fancier method.
  * 'wechsel' : NOT IMPLEMENTED. WECHSEL-style / typology-informed initialisation needs aligned static word embeddings for both
                languages and a bilingual dictionary; it is the planned research track.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

STRATEGIES = ("random", "mean")


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte <-> printable-unicode table used by byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}


def bytelevel_token_to_text(token: str) -> str | None:
    """Decode a byte-level BPE token to text. Returns None if it is an incomplete UTF-8 sequence."""
    try:
        return bytes(_UNICODE_TO_BYTE[c] for c in token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def subword_mean_init(old_emb: np.ndarray, token_texts: Sequence[str | None], base_encode: Callable[[str], list[int]],
                      seed: int = 0) -> tuple[np.ndarray, dict[str, int]]:
    """New embedding matrix (len(token_texts), d). Tokens whose text is None/empty fall back to random init."""
    old_emb = np.asarray(old_emb, dtype=np.float32)
    rng = np.random.default_rng(seed)
    mu, sd = old_emb.mean(0), old_emb.std()
    new = np.empty((len(token_texts), old_emb.shape[1]), dtype=np.float32)
    stats = {"mean": 0, "random_fallback": 0}
    for i, text in enumerate(token_texts):
        ids = [j for j in (base_encode(text) if text else []) if 0 <= j < len(old_emb)]
        if ids:
            new[i] = old_emb[ids].mean(0)
            stats["mean"] += 1
        else:
            new[i] = rng.normal(mu, sd, old_emb.shape[1])
            stats["random_fallback"] += 1
    return new, stats


def random_init(old_emb: np.ndarray, n_tokens: int, seed: int = 0) -> np.ndarray:
    old_emb = np.asarray(old_emb, dtype=np.float32)
    rng = np.random.default_rng(seed)
    return rng.normal(old_emb.mean(0), old_emb.std(), (n_tokens, old_emb.shape[1])).astype(np.float32)


def token_texts_from_tokenizer(tokens: Iterable[str], specials: set[str], byte_level: bool = True) -> list[str | None]:
    out: list[str | None] = []
    for t in tokens:
        if t in specials:
            out.append(None)
        else:
            out.append(bytelevel_token_to_text(t) if byte_level else t.replace("\u2581", " ").strip() or None)
    return out


def apply_embedding_init(model, base_tokenizer, new_tokenizer, strategy: str = "mean", byte_level: bool = True, seed: int = 0) -> dict:
    """Resize `model` to `new_tokenizer` and initialise the new rows with `strategy`. Needs torch (not exercised in CI)."""
    if strategy == "wechsel":
        raise NotImplementedError("WECHSEL/typology-informed initialisation is planned, not implemented (see module docstring)")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    import torch

    old = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    n_new = len(new_tokenizer)
    if strategy == "random":
        new, stats = random_init(old, n_new, seed), {"random": n_new}
    else:
        tokens = new_tokenizer.convert_ids_to_tokens(list(range(n_new)))
        texts = token_texts_from_tokenizer(tokens, set(new_tokenizer.all_special_tokens), byte_level)
        new, stats = subword_mean_init(old, texts, lambda s: base_tokenizer.encode(s, add_special_tokens=False), seed)
    model.resize_token_embeddings(n_new)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(torch.from_numpy(new))
        out = model.get_output_embeddings()
        if out is not None and out.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
            out.weight.copy_(torch.from_numpy(new))        # untied head: start from the same matrix
    return stats