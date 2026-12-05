"""Continual pre-training with LoRA. EXPERIMENTAL: not exercised in CI (needs torch, a model download and ideally a GPU).

Honest scope: the original 'Typology-Init vs Random-Init' ablation ran the same code in both branches and trained for 10 steps.
Here the two strategies are genuinely different ('mean' subword-mean vs 'random'), training length comes from the config, an eval loss
on a held-out split is reported, and results are written to disk. WECHSEL-style typology-informed initialisation is NOT implemented.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from itertools import chain
from pathlib import Path

from urdu_rag.configs.schema import CPTConfig, LoRAConfig
from urdu_rag.core.model_setup import LoRAModelInitializer

logger = logging.getLogger(__name__)


class CPTTrainer:
    def __init__(self, lora_cfg: LoRAConfig, cpt_cfg: CPTConfig):
        self.lora_cfg, self.cpt_cfg = lora_cfg, cpt_cfg

    def train(self, data_file: str | Path, init_strategy: str = "mean", smoke_test: bool = False) -> dict:
        # Heavy imports are INSIDE the method so `urdu-rag --help`, `status`, etc. work without torch.
        from datasets import load_dataset
        from transformers import AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments

        c = self.cpt_cfg
        tok = AutoTokenizer.from_pretrained(str(c.tokenizer_dir))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token or "<pad>"
        model, trainable, total = LoRAModelInitializer(self.lora_cfg).initialize(tokenizer=tok, init_strategy=init_strategy)

        raw = load_dataset("json", data_files=str(data_file), split="train")
        enc = raw.map(lambda b: tok(b["text"], add_special_tokens=False), batched=True, remove_columns=raw.column_names)

        def group(batch):                                     # pack documents into fixed-length blocks (no wasted truncation)
            eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
            ids = list(chain.from_iterable(x + eos for x in batch["input_ids"]))
            n = (len(ids) // c.max_length) * c.max_length
            blocks = [ids[i:i + c.max_length] for i in range(0, n, c.max_length)]
            return {"input_ids": blocks, "attention_mask": [[1] * c.max_length for _ in blocks]}

        blocks = enc.map(group, batched=True, remove_columns=enc.column_names)
        if len(blocks) < 10:
            raise ValueError(f"only {len(blocks)} training blocks; need more data for any meaningful CPT run")
        split = blocks.train_test_split(test_size=max(c.eval_fraction, 1.0 / len(blocks)), seed=c.seed)
        tokens_seen_per_epoch = len(split["train"]) * c.max_length

        out_dir = Path(c.output_dir) / f"{init_strategy}{'_smoke' if smoke_test else ''}"
        args = TrainingArguments(output_dir=str(out_dir), per_device_train_batch_size=c.batch_size,
                                 gradient_accumulation_steps=c.grad_accum, learning_rate=c.learning_rate,
                                 num_train_epochs=c.epochs, max_steps=10 if smoke_test else (c.max_steps or -1),
                                 logging_steps=10, save_strategy="no", report_to="none", seed=c.seed,
                                 bf16=False, remove_unused_columns=False)
        trainer = Trainer(model=model, args=args, train_dataset=split["train"], eval_dataset=split["test"],
                          data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
        t0 = time.time()
        result = trainer.train()
        eval_metrics = trainer.evaluate()
        merged = trainer.model.merge_and_unload()             # embeddings are trained, so save the merged model
        merged.save_pretrained(out_dir / "model")
        tok.save_pretrained(out_dir / "model")
        cfg_blob = json.dumps([self.lora_cfg.model_dump(mode="json"), c.model_dump(mode="json")], sort_keys=True)
        report = {"init_strategy": init_strategy, "smoke_test": smoke_test, "train_loss": result.training_loss,
                  "eval_loss": eval_metrics.get("eval_loss"), "steps": result.global_step,
                  "train_blocks": len(split["train"]), "tokens_per_epoch": tokens_seen_per_epoch,
                  "trainable_params": trainable, "total_params": total, "seconds": round(time.time() - t0, 1),
                  "seed": c.seed, "config_hash": hashlib.sha256(cfg_blob.encode()).hexdigest()[:12]}
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("CPT report: %s", report)
        if smoke_test:
            logger.warning("SMOKE TEST ONLY: 10 steps. These numbers say nothing about the quality of either initialisation.")
        return report