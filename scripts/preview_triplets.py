import json

print("Previewing the first 2 hard-negative triplets:\n")

with open("data/train_triplets.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 2:
            break
        d = json.loads(line)
        print(f"--- Triplet {i+1} ---")
        print(f"Query   : {d['query'][:80]}...")
        print(f"Positive: {d['positive'][:100]}...")
        print(f"Negative: {d['negative'][:100]}...")
        print()
