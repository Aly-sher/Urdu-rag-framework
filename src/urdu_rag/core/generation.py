"""Grounded answer generation: prompt building, abstention and citation checks are pure and tested; the LLM call is optional."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

ABSTAIN_MESSAGE = "معذرت، فراہم کردہ دستاویزات میں اس سوال کا جواب موجود نہیں ہے۔"   # 'Sorry, the provided documents do not contain the answer.'
_CITE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Context:
    doc_id: str
    text: str
    score: float


def should_abstain(contexts: Sequence[Context], min_score: float) -> bool:
    """Deterministic abstention: no context, or the best retrieval score is below the threshold (tune on the dev split)."""
    return not contexts or max(c.score for c in contexts) < min_score


def build_prompt(query: str, contexts: Sequence[Context]) -> str:
    numbered = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(contexts, start=1))
    return ("آپ ایک احتیاط سے جواب دینے والے معاون ہیں۔ صرف نیچے دیے گئے حوالوں کی بنیاد پر اردو میں جواب دیں۔ "
            "ہر دعوے کے بعد حوالہ نمبر [1] کی شکل میں لکھیں۔ اگر جواب حوالوں میں نہیں ہے تو صاف کہہ دیں کہ جواب موجود نہیں۔\n\n"
            f"حوالے:\n{numbered}\n\nسوال: {query}\n\nجواب:")


def extract_citations(answer: str) -> list[int]:
    return sorted({int(m) for m in _CITE.findall(answer)})


def invalid_citations(answer: str, n_contexts: int) -> list[int]:
    """Citation numbers that point to a passage that was never provided."""
    return [c for c in extract_citations(answer) if not 1 <= c <= n_contexts]


class UrduRAGGenerator:
    """Loads a causal LM (a hub model name or a merged local model directory) and answers from retrieved contexts."""

    def __init__(self, model_name_or_dir: str, device: str | None = None, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_dir).to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def answer(self, query: str, contexts: Sequence[Context], min_score: float = 0.0) -> dict:
        if should_abstain(contexts, min_score):
            return {"answer": ABSTAIN_MESSAGE, "abstained": True, "invalid_citations": [], "prompt": None}
        import torch

        prompt = build_prompt(query, contexts)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return {"answer": text, "abstained": False, "invalid_citations": invalid_citations(text, len(contexts)), "prompt": prompt}