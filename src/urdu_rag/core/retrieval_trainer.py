"""Bi-encoder fine-tuning with InfoNCE (MultipleNegativesRankingLoss). Needs `urdu-rag[ml]`; not exercised in CI."""
from __future__ import annotations

import logging
from pathlib import Path

from urdu_rag.configs.schema import RetrievalConfig
from urdu_rag.core.corpus import read_jsonl
from urdu_rag.core.data_processor import check_query_overlap

logger = logging.getLogger(__name__)


class BiEncoderTrainer:
    def __init__(self, config: RetrievalConfig):
        self.config = config

    @staticmethod
    def load_triplets(path: str | Path) -> list[dict]:
        rows = list(read_jsonl(path))
        bad = [i for i, r in enumerate(rows) if not all(k in r for k in ("query", "positive", "negative"))]
        if bad:
            raise ValueError(f"triplets missing query/positive/negative at rows {bad[:5]}")
        return rows

    def train(self, train_file: str | Path, eval_queries: list[str] | None = None) -> Path:
        """Train on `train_file`. If `eval_queries` is given, refuses to train when any of them appears in the training data."""
        c = self.config
        rows = self.load_triplets(train_file)
        if eval_queries:
            leaked = check_query_overlap([r["query"] for r in rows], eval_queries)
            if leaked:
                raise ValueError(f"{len(leaked)} evaluation queries appear in the training triplets (leakage): {leaked[:3]}")
        if len(rows) < 100:
            logger.warning("Only %d training triplets. This is a smoke test; do not report results from it.", len(rows))
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from sentence_transformers.datasets import NoDuplicatesDataLoader

        model = SentenceTransformer(c.base_model_name)
        model.max_seq_length = c.max_seq_length
        examples = [InputExample(texts=[r["query"], r["positive"], r["negative"]]) for r in rows]
        # NoDuplicatesDataLoader prevents identical texts in a batch from acting as false in-batch negatives
        loader = NoDuplicatesDataLoader(examples, batch_size=min(c.batch_size, max(2, len(examples))))
        loss = losses.MultipleNegativesRankingLoss(model)
        model.fit(train_objectives=[(loader, loss)], epochs=c.epochs, optimizer_params={"lr": c.learning_rate},
                  warmup_steps=max(1, int(0.1 * len(loader) * c.epochs)), show_progress_bar=True)
        Path(c.output_dir).mkdir(parents=True, exist_ok=True)
        model.save(str(c.output_dir))
        return Path(c.output_dir)