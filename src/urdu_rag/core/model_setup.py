"""Base model + LoRA adapters. Heavy dependencies are imported lazily (install `urdu-rag[ml]`)."""
from __future__ import annotations

import logging
from typing import Any

from urdu_rag.configs.schema import LoRAConfig

logger = logging.getLogger(__name__)


def count_parameters(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


class LoRAModelInitializer:
    def __init__(self, config: LoRAConfig):
        self.config = config

    def initialize(self, tokenizer: Any = None, init_strategy: str = "mean") -> tuple[Any, int, int]:
        """Load the base model, optionally swap in a new tokenizer (initialising the new embedding rows), attach LoRA.

        When a tokenizer is swapped, the embedding matrix (and the tied output head) is made trainable too. Otherwise the new tokens
        would stay at their initial values and could never be learned. Because of that, the trainable fraction is reported honestly
        and will exceed the usual 'under 1%' of pure LoRA.
        """
        # Heavy imports are INSIDE the method so `urdu-rag --help`, `status`, etc. work without torch.
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from urdu_rag.core.embedding_init import apply_embedding_init

        cfg = self.config
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name, torch_dtype=dtype)
        if tokenizer is not None:
            base_tok = AutoTokenizer.from_pretrained(cfg.base_model_name)
            stats = apply_embedding_init(model, base_tok, tokenizer, strategy=init_strategy)
            logger.info("Embedding init '%s': %s", init_strategy, stats)
        lora = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=cfg.target_modules,
                          bias="none", task_type=TaskType.CAUSAL_LM)
        peft_model = get_peft_model(model, lora)
        if tokenizer is not None:
            peft_model.get_input_embeddings().weight.requires_grad_(True)
            out = peft_model.get_output_embeddings()
            if out is not None:
                out.weight.requires_grad_(True)
        trainable, total = count_parameters(peft_model)
        logger.info("Trainable parameters: %d / %d (%.2f%%)", trainable, total, 100 * trainable / total)
        return peft_model, trainable, total