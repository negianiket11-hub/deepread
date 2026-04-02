from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

BASE_MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = r"c:\Users\Aniket Negi\Coding\Book teacher\book_explainer_qwen"
MERGED_PATH  = r"c:\Users\Aniket Negi\Coding\Book teacher\book_explainer_merged"

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    trust_remote_code=True,
)

print("Loading adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)

print("Merging...")
model = model.merge_and_unload()

print("Saving merged model...")
model.save_pretrained(MERGED_PATH)
tokenizer.save_pretrained(MERGED_PATH)

print(f"Done! Merged model saved to: {MERGED_PATH}")
