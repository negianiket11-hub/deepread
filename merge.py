import glob
import json
import os
import random

INPUT_FILES  = "*_training_data.jsonl"
OUTPUT_FILE  = "training_data_final.jsonl"

# ─── Collect all examples ─────────────────────────────────────────────────────

all_examples = []

for f in sorted(glob.glob(INPUT_FILES)):
    count = 0
    with open(f, encoding='utf-8') as fh:
        for line in fh:
            try:
                record = json.loads(line)
                output = record.get("output", "")
                if all(key in output for key in ["SIMPLE:", "DEEP:", "EXAMPLE:", "CONTEXT:"]):
                    all_examples.append(record)
                    count += 1
            except json.JSONDecodeError:
                continue
    book = os.path.basename(f).replace("_training_data.jsonl", "")
    print(f"  {book:<35} {count} examples")

# ─── Shuffle to mix books together ────────────────────────────────────────────

random.shuffle(all_examples)

# ─── Save final file ──────────────────────────────────────────────────────────

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for ex in all_examples:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print(f"\nTotal examples : {len(all_examples)}")
print(f"Saved to       : {OUTPUT_FILE}")
print(f"\nUpload '{OUTPUT_FILE}' to your Google Drive before opening Colab.")
