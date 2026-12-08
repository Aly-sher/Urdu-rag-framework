from pathlib import Path

from datasets import load_dataset

# Ensure the raw directory exists
Path("data/raw").mkdir(parents=True, exist_ok=True)

print("Downloading LEGAL-UQA dataset from Hugging Face...")
ds = load_dataset('nlp-anonymous-researcher/LEGAL-UQA')

print("Saving train split...")
ds['train'].to_json('data/raw/legal_uqa_train.jsonl')

print("Saving validation split...")
ds['validation'].to_json('data/raw/legal_uqa_val.jsonl')

total = len(ds['train']) + len(ds['validation'])
print(f"✅ Successfully downloaded {total} Urdu QA examples!")