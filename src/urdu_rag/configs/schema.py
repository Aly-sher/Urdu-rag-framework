from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


class TypologyConfig(BaseModel):
    target_lang: str = "urd"
    anchor_langs: List[str] = Field(default_factory=lambda: ["hin", "fas", "eng"])
    min_overlap: int = 20


class TokenizerConfig(BaseModel):
    corpus_path: Path = Path("data/urdu_passages.jsonl")
    text_dump_path: Path = Path("data/urdu_tokenizer_corpus.txt")
    vocab_size: int = 32000
    byte_level: bool = True
    output_dir: Path = Path("data/tokenizer")


class LoRAConfig(BaseModel):
    base_model_name: str = "Qwen/Qwen2.5-0.5B"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # Attention AND MLP projections (the original config listed attention only while the README claimed both).
    target_modules: List[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    output_dir: Path = Path("data/lora_model")


class CPTConfig(BaseModel):
    tokenizer_dir: Path = Path("data/tokenizer")
    output_dir: Path = Path("runs/cpt")
    max_length: int = 256
    batch_size: int = 4
    grad_accum: int = 4
    learning_rate: float = 2e-4
    epochs: float = 1.0
    max_steps: Optional[int] = None          # None = use epochs
    eval_fraction: float = 0.02
    seed: int = 42


class RetrievalConfig(BaseModel):
    base_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    output_dir: Path = Path("data/bi_encoder")
    epochs: int = 3
    batch_size: int = 32
    learning_rate: float = 2e-5
    max_seq_length: int = 256
    seed: int = 42