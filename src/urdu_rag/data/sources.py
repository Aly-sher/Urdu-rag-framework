"""Fetch bounded, seeded samples of documents from Hugging Face datasets (roadmap stage 1). Needs `urdu-rag[ml]` and network."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

from urdu_rag.core.corpus import write_jsonl

logger = logging.getLogger(__name__)


def fetch_hf_documents(out_path: Path | str, dataset: str, config: Optional[str] = None, samples: int = 10000, seed: int = 0,
                       text_field: str = "text", id_field: Optional[str] = "id", url_field: Optional[str] = "url",
                       source_id: str = "hf_dataset", license_text: str = "see licence register", split: str = "train",
                       shuffle_buffer: int = 10000, loader: Optional[Callable] = None) -> int:
    """Stream up to `samples` documents (approximately random: seeded buffer shuffle) and write them as JSONL.

    `loader(dataset, config, split)` must return an iterable supporting `.shuffle(seed=..., buffer_size=...)`; the default uses
    `datasets.load_dataset(..., streaming=True)`. Always record the dataset revision in your licence register and manifest.
    """
    if loader is None:
        from datasets import load_dataset

        loader = lambda ds, cfg, sp: load_dataset(ds, cfg, split=sp, streaming=True)  # noqa: E731
    stream = loader(dataset, config, split).shuffle(seed=seed, buffer_size=shuffle_buffer)
    rows = []
    for i, row in enumerate(stream):
        if i >= samples:
            break
        rows.append({"id": f"{source_id}-{row.get(id_field, i) if id_field else i}", "text": row[text_field], "source": source_id,
                     "license": license_text, "url": row.get(url_field, "") if url_field else ""})
    n = write_jsonl(out_path, rows)
    logger.info("Wrote %d documents from %s/%s to %s (seed=%d)", n, dataset, config, out_path, seed)
    return n