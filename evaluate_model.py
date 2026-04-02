from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import re
import time
import os

BASE_MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "book_explainer_qwen")

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("Model ready!\n")


# ── TEST PASSAGES (different books, styles, difficulty levels) ─────────────

TEST_CASES = [
    {
        "book": "1984",
        "genre": "Political Fiction",
        "difficulty": "Medium",
        "passage": "Winston Smith walked to the telescreen. He knew he was being watched at all times. The Party had eyes everywhere and the thought police would arrest anyone who showed disloyalty. He kept his face neutral, his thoughts carefully blank."
    },
    {
        "book": "Meditations",
        "genre": "Philosophy",
        "difficulty": "Hard",
        "passage": "You have power over your mind, not outside events. Realize this, and you will find strength. The impediment to action advances action. What stands in the way becomes the way."
    },
    {
        "book": "Siddhartha",
        "genre": "Spiritual Fiction",
        "difficulty": "Medium",
        "passage": "Siddhartha had one single goal — to become empty, to become empty of thirst, desire, dreams, pleasure and sorrow — to let the Self die. No longer to be Self, to experience the peace of an emptied heart."
    },
    {
        "book": "Crime and Punishment",
        "genre": "Psychological Fiction",
        "difficulty": "Hard",
        "passage": "Pain and suffering are always inevitable for a large intelligence and a deep heart. The really great men must, I think, have great sadness on earth. Raskolnikov felt that he was beginning to lose his reason."
    },
    {
        "book": "Animal Farm",
        "genre": "Satire",
        "difficulty": "Easy",
        "passage": "All animals are equal, but some animals are more equal than others. The pigs had come to an agreement with the humans. The revolution was over, and things had returned to how they were before."
    },
]


# ── EVALUATION FUNCTIONS ───────────────────────────────────────────────────

def generate(passage, book):
    system = "You are an expert at explaining complex and dense books deeply and simply. Given a passage, explain it with: a simple explanation, deep analysis, real-world example, and its context in the book."
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nBook: {book}\n\nExplain this passage:\n{passage}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    start  = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
        )
    elapsed = time.time() - start
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response, elapsed


def score_format(response):
    """Check if all 4 sections are present."""
    sections = ["SIMPLE:", "DEEP:", "EXAMPLE:", "CONTEXT:"]
    found = [s for s in sections if s in response]
    return len(found), found


def score_length(response):
    """Score based on word count per section."""
    words = len(response.split())
    if words < 50:   return "Too short", words
    if words < 150:  return "Short", words
    if words < 300:  return "Good", words
    return "Detailed", words


def score_relevance(response, passage):
    """Check if response mentions key words from passage."""
    passage_words = set(w.lower() for w in passage.split() if len(w) > 4)
    response_words = set(w.lower() for w in response.split())
    overlap = passage_words & response_words
    pct = len(overlap) / max(len(passage_words), 1) * 100
    if pct > 30: return "High", pct
    if pct > 15: return "Medium", pct
    return "Low", pct


# ── RUN EVALUATION ─────────────────────────────────────────────────────────

print("=" * 70)
print("  MODEL EVALUATION REPORT")
print("=" * 70)

total_format  = 0
total_tests   = len(TEST_CASES)
results       = []

for i, tc in enumerate(TEST_CASES):
    print(f"\n[{i+1}/{total_tests}] {tc['book']} ({tc['genre']}, {tc['difficulty']})")
    print("-" * 70)

    response, elapsed = generate(tc['passage'], tc['book'])

    # Score it
    fmt_score, fmt_found = score_format(response)
    len_label, word_count = score_length(response)
    rel_label, rel_pct    = score_relevance(response, tc['passage'])

    total_format += fmt_score

    print(f"PASSAGE : {tc['passage'][:100]}...")
    print(f"\nRESPONSE:\n{response}")
    print(f"\n--- SCORES ---")
    print(f"Format    : {fmt_score}/4 sections present {fmt_found}")
    print(f"Length    : {len_label} ({word_count} words)")
    print(f"Relevance : {rel_label} ({rel_pct:.0f}% keyword overlap)")
    print(f"Speed     : {elapsed:.1f} seconds")

    results.append({
        "book": tc['book'],
        "format": fmt_score,
        "words": word_count,
        "relevance": rel_pct,
        "speed": elapsed,
    })


# ── SUMMARY ────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  SUMMARY")
print("=" * 70)

avg_format    = sum(r['format'] for r in results) / total_tests
avg_words     = sum(r['words'] for r in results) / total_tests
avg_relevance = sum(r['relevance'] for r in results) / total_tests
avg_speed     = sum(r['speed'] for r in results) / total_tests

print(f"Format adherence : {avg_format:.1f}/4 avg sections ({avg_format/4*100:.0f}%)")
print(f"Response length  : {avg_words:.0f} words average")
print(f"Relevance        : {avg_relevance:.0f}% keyword overlap average")
print(f"Speed            : {avg_speed:.1f} seconds per response")
print()
print("Per book breakdown:")
print(f"{'Book':<30} {'Format':>8} {'Words':>8} {'Relevance':>12}")
print("-" * 60)
for r in results:
    print(f"{r['book']:<30} {r['format']}/4{' ':>5} {r['words']:>8} {r['relevance']:>10.0f}%")

print("\nDone!")
