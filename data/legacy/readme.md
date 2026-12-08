Files kept for reference only; **do not train on them**.

* `training_triplets_OLD_noisy.jsonl`: produced by the original miner. Negatives are whole Wikipedia articles (thousands of
  characters, truncated by the encoder), matched mostly on function words, and can include relevant documents. Regenerate
  triplets with `urdu-rag mine-hard-negatives` instead.