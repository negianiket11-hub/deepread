# ═══════════════════════════════════════════════════════════════
#  BOOK EXPLAINER LLM — TRAINING SCRIPT
#  Run this on Google Colab (Runtime → Change runtime → T4 GPU)
#  Paste each CELL block into a separate Colab cell
# ═══════════════════════════════════════════════════════════════


# ─── CELL 1: Install Libraries ────────────────────────────────
# Paste and run this first

"""
!pip install unsloth
!pip install transformers datasets trl peft accelerate bitsandbytes
"""


# ─── CELL 2: Mount Google Drive ───────────────────────────────

"""
from google.colab import drive
drive.mount('/content/drive')
"""


# ─── CELL 3: Load Training Data ───────────────────────────────

"""
import json

DATA_PATH = '/content/drive/MyDrive/training_data_final.jsonl'

examples = []
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        try:
            examples.append(json.loads(line))
        except:
            continue

print(f"Loaded {len(examples)} training examples")
print()
print("Sample:")
print("INPUT :", examples[0]['input'][:200])
print("OUTPUT:", examples[0]['output'][:200])
"""


# ─── CELL 4: Format Data for Training ────────────────────────

"""
def format_example(ex):
    system = "You are an expert at explaining complex and dense books deeply and simply. Given a passage, explain it with: a simple explanation, deep analysis, real-world example, and its context in the book."
    user   = f"Book: {ex.get('book', 'Unknown')}\n\nExplain this passage:\n{ex['input']}"
    asst   = ex['output']

    # ChatML format — matches Qwen2.5 and the Modelfile template
    return {
        "text": f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>"
    }

formatted = [format_example(ex) for ex in examples]

from datasets import Dataset
dataset = Dataset.from_list(formatted)

# 90% train, 10% validation
split = dataset.train_test_split(test_size=0.1, seed=42)
train_data = split['train']
val_data   = split['test']

print(f"Train : {len(train_data)} examples")
print(f"Val   : {len(val_data)} examples")
print()
print("Formatted sample:")
print(formatted[0]['text'][:400])
"""


# ─── CELL 5: Load Base Model (Qwen2.5 1.5B) ──────────────────

"""
from unsloth import FastLanguageModel
import torch

MAX_SEQ_LENGTH = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name   = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    max_seq_length = MAX_SEQ_LENGTH,
    dtype          = None,
    load_in_4bit   = True,
)

print("Model loaded.")
"""


# ─── CELL 6: Apply LoRA ───────────────────────────────────────

"""
model = FastLanguageModel.get_peft_model(
    model,
    r              = 16,       # LoRA rank
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    lora_alpha     = 32,
    lora_dropout   = 0.05,
    bias           = "none",
    use_gradient_checkpointing = "unsloth",
    random_state   = 42,
)

print("LoRA applied.")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
"""


# ─── CELL 7: Train ───────────────────────────────────────────

"""
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model        = model,
    tokenizer    = tokenizer,
    train_dataset= train_data,
    eval_dataset = val_data,
    dataset_text_field = "text",
    max_seq_length     = MAX_SEQ_LENGTH,
    args = TrainingArguments(
        output_dir             = "/content/checkpoints",
        num_train_epochs       = 2,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        learning_rate          = 2e-4,
        warmup_steps           = 100,
        lr_scheduler_type      = "cosine",
        fp16                   = not torch.cuda.is_bf16_supported(),
        bf16                   = torch.cuda.is_bf16_supported(),
        logging_steps          = 50,
        eval_strategy          = "steps",
        eval_steps             = 200,
        save_steps             = 500,
        save_total_limit       = 2,
        report_to              = "none",
    ),
)

print("Starting training...")
print(f"Total steps: ~{len(train_data) // (4 * 4) * 2}")
trainer.train()
print("Training complete!")
"""


# ─── CELL 8: Save Model to Google Drive ──────────────────────

"""
SAVE_PATH = "/content/drive/MyDrive/book_explainer_model"

# Save LoRA adapter
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print(f"Model saved to Google Drive: {SAVE_PATH}")
"""


# ─── CELL 9: Test the Model ───────────────────────────────────

"""
FastLanguageModel.for_inference(model)

test_passage = '''
Winston Smith walked to the telescreen. He knew he was being watched
at all times. The Party had eyes everywhere and the thought police
would arrest anyone who showed disloyalty. He kept his face neutral,
his thoughts carefully blank.
'''

# ChatML format — must match the format used in Cell 4
prompt = f"<|im_start|>system\nYou are an expert at explaining complex and dense books deeply and simply. Given a passage, explain it with: a simple explanation, deep analysis, real-world example, and its context in the book.<|im_end|>\n<|im_start|>user\nBook: 1984\n\nExplain this passage:\n{test_passage}<|im_end|>\n<|im_start|>assistant\n"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens = 600,
    temperature    = 0.7,
    top_p          = 0.9,
    do_sample      = True,
)

response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
print(response)
"""


# ─── CELL 10: Convert to GGUF (for Ollama on your laptop) ────

"""
# Save as GGUF Q4 — runs on your laptop via Ollama
model.save_pretrained_gguf(
    "/content/drive/MyDrive/book_explainer_gguf",
    tokenizer,
    quantization_method = "q4_k_m"
)

print("GGUF model saved! Download from Google Drive and load into Ollama.")
"""
