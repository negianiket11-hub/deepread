from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import os

BASE_MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "book_explainer_qwen")

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("Model ready!\n")

def explain(passage, book="Unknown"):
    system = "You are an expert at explaining complex and dense books deeply and simply. Given a passage, explain it with: a simple explanation, deep analysis, real-world example, and its context in the book."
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nBook: {book}\n\nExplain this passage:\n{passage}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response


# Test passage
passage = """
Winston Smith walked to the telescreen. He knew he was being watched
at all times. The Party had eyes everywhere and the thought police
would arrest anyone who showed disloyalty. He kept his face neutral,
his thoughts carefully blank.
"""

print("=" * 60)
print("PASSAGE:", passage.strip())
print("=" * 60)
print(explain(passage, book="1984"))
