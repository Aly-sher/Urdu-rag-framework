# convert_tokenizer.py
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

# 1. Load the trained tokenizers JSON file
fast_tokenizer = Tokenizer.from_file("data/tokenizer_5k/tokenizer.json")

# 2. Wrap it for Hugging Face transformers with standard special tokens
hf_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=fast_tokenizer,
    pad_token="<pad>",
    unk_token="<unk>",
    bos_token="<s>",
    eos_token="</s>"
)

# 3. Save it in the Hugging Face format (creates config.json, tokenizer_config.json, etc.)
output_dir = "data/tokenizer_5k_hf"
hf_tokenizer.save_pretrained(output_dir)

print(f"✅ Successfully saved Hugging Face compatible tokenizer to {output_dir}")

# 4. Quick test to prove it works
test_text = "اسلام آباد پاکستان کا دارالحکومت ہے۔"
encoded = hf_tokenizer.encode(test_text)
print(f"Original: {test_text}")
print(f"Tokens:   {encoded}")
print(f"Decoded:  {hf_tokenizer.decode(encoded)}")