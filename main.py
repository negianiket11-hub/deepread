import fitz
import anthropic
import re
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

PDF_PATH   = "orwell1984.pdf"
API_KEY    = os.getenv("ANTHROPIC_API_KEY")   # set this in your environment before running
MODEL      = "claude-haiku-4-5-20251001"
MIN_WORDS  = 100
MAX_WORDS  = 250
WORKERS    = 5
RATE_LIMIT = 40   # requests per minute (stay under account limit)

# ─────────────────────────────────────────────────────────────────────────────


# ─── RATE LIMITER ─────────────────────────────────────────────────────────────

class RateLimiter:
    def __init__(self, max_per_minute):
        self.max_per_minute = max_per_minute
        self.lock = threading.Lock()
        self.timestamps = []

    def acquire(self):
        with self.lock:
            now = time.time()
            self.timestamps = [t for t in self.timestamps if now - t < 60]
            if len(self.timestamps) >= self.max_per_minute:
                sleep_for = 60 - (now - self.timestamps[0]) + 0.1
                time.sleep(sleep_for)
                now = time.time()
                self.timestamps = [t for t in self.timestamps if now - t < 60]
            self.timestamps.append(now)

rate_limiter = RateLimiter(RATE_LIMIT)


# ─── EXTRACT TEXT ─────────────────────────────────────────────────────────────

def get_book_title(pdf_path):
    doc = fitz.open(pdf_path)
    title = doc.metadata.get("title", "").strip()
    doc.close()
    if title:
        return title
    return os.path.splitext(os.path.basename(pdf_path))[0].replace("_", " ").replace("-", " ").title()


def find_content_start(doc):
    """
    Auto-detect where actual book content starts.
    Priority 1: Find first page with a Chapter/Part marker (most reliable).
    Priority 2: Fall back to first page with 80+ words that isn't front matter.
    """
    chapter_markers = re.compile(
        r'\b(chapter|part one|part two|part three|prologue|book one|book i)\b',
        re.IGNORECASE
    )
    front_matter_keywords = [
        'project gutenberg', 'copyright', 'isbn', 'published by',
        'all rights reserved', 'ebook', 'typeset', 'ebook no',
        'was born in', 'civil servant', 'attended eton', 'pseudonym'
    ]

    # Pass 1: look for explicit chapter/part marker (first 30 pages)
    for i, page in enumerate(doc[:30]):
        text = page.get_text().strip()
        if chapter_markers.search(text):
            return i

    # Pass 2: fallback — first page with 80+ words and no front matter keywords
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if any(kw in text.lower() for kw in front_matter_keywords):
            continue
        if len(text.split()) >= 80:
            return i

    return 0


def clean_text(text):
    """Remove common PDF artifacts from extracted text."""
    # Remove standalone page numbers (a line with just a number)
    text = re.sub(r'\n\s*\d{1,4}\s*\n', '\n', text)
    # Remove Project Gutenberg style headers/footers
    text = re.sub(r'project gutenberg.*?\n', '', text, flags=re.IGNORECASE)
    # Collapse excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    start_page = find_content_start(doc)
    # Skip last page if it's just a page number or blank
    end_page = len(doc)
    last = doc[-1].get_text().strip()
    if len(last.split()) < 5:
        end_page -= 1
    pages = [doc[i].get_text() for i in range(start_page, end_page)]
    doc.close()
    raw = "\n\n".join(pages)
    return clean_text(raw)


# ─── CHUNKING (200-250 WORDS, PARAGRAPH-BASED) ────────────────────────────────

def chunk_text(text):
    raw = re.split(r'\n\s*\n', text)
    paragraphs = [re.sub(r'\s+', ' ', p).strip() for p in raw if p.strip()]

    chunks, buffer, buf_words = [], [], 0

    for para in paragraphs:
        pw = len(para.split())

        if pw > MAX_WORDS:
            if buffer:
                chunks.append(" ".join(buffer))
                buffer, buf_words = [], 0
            sentences = re.split(r'(?<=[.!?])\s+', para.strip())
            sb, sw = [], 0
            for s in sentences:
                w = len(s.split())
                if sw + w > MAX_WORDS and sb:
                    chunks.append(" ".join(sb))
                    sb, sw = [s], w
                else:
                    sb.append(s)
                    sw += w
            if sb:
                if sw < MIN_WORDS:
                    buffer, buf_words = sb, sw
                else:
                    chunks.append(" ".join(sb))
        else:
            if buf_words + pw > MAX_WORDS and buf_words >= MIN_WORDS:
                chunks.append(" ".join(buffer))
                buffer, buf_words = [para], pw
            else:
                buffer.append(para)
                buf_words += pw

    if buffer:
        chunks.append(" ".join(buffer))

    return chunks


# ─── EXPLAIN CHUNK ────────────────────────────────────────────────────────────

client = None  # initialised in main() after API key check


def explain_chunk(index, chunk, book_title):
    prompt = f"""You are an expert at making complex and dense books deeply understandable to any reader.

Book: {book_title}

Analyze the passage below and respond in EXACTLY this format (no extra text):

SIMPLE: [Plain explanation anyone can understand. 2-3 sentences.]
DEEP: [Deeper meaning, philosophy, subtext or significance. 3-4 sentences.]
EXAMPLE: [A relatable modern real-world analogy that makes this click instantly.]
CONTEXT: [How this connects to the book's bigger themes. 1-2 sentences.]

Passage:
{chunk}"""

    rate_limiter.acquire()
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        return index, response.content[0].text.strip(), None
    except Exception as e:
        return index, None, str(e)


def parse_explanation(raw):
    if not raw:
        return {"simple": "", "deep": "", "example": "", "context": ""}
    result = {}
    patterns = {
        "simple":  r'SIMPLE:\s*(.*?)(?=DEEP:|EXAMPLE:|CONTEXT:|$)',
        "deep":    r'DEEP:\s*(.*?)(?=SIMPLE:|EXAMPLE:|CONTEXT:|$)',
        "example": r'EXAMPLE:\s*(.*?)(?=SIMPLE:|DEEP:|CONTEXT:|$)',
        "context": r'CONTEXT:\s*(.*?)(?=SIMPLE:|DEEP:|EXAMPLE:|$)',
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, raw, re.DOTALL | re.IGNORECASE)
        result[key] = match.group(1).strip() if match else ""
    return result


# ─── PROGRESS ─────────────────────────────────────────────────────────────────

def progress_file(pdf_path):
    return os.path.splitext(pdf_path)[0] + "_progress.json"


def load_progress(pdf_path):
    pf = progress_file(pdf_path)
    if os.path.exists(pf):
        with open(pf, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"chunks": [], "explanations": {}, "done": []}


def save_progress(pdf_path, chunks, explanations, done):
    with open(progress_file(pdf_path), 'w', encoding='utf-8') as f:
        json.dump({"chunks": chunks, "explanations": explanations, "done": done}, f,
                  ensure_ascii=False, indent=2)


# ─── SAVE TRAINING DATA ───────────────────────────────────────────────────────

def save_training_data(chunks, explanations, book_title, pdf_path):
    out = os.path.splitext(pdf_path)[0] + "_training_data.jsonl"
    with open(out, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            expl = explanations.get(str(i))
            if not expl:
                continue
            parts = []
            if expl.get("simple"):  parts.append(f"SIMPLE: {expl['simple']}")
            if expl.get("deep"):    parts.append(f"DEEP: {expl['deep']}")
            if expl.get("example"): parts.append(f"EXAMPLE: {expl['example']}")
            if expl.get("context"): parts.append(f"CONTEXT: {expl['context']}")
            record = {
                "instruction": "Explain this book passage simply and deeply with a real-world example and its context in the book.",
                "input": chunk,
                "output": "\n".join(parts),
                "book": book_title
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nTraining data saved → {out}")
    return out


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    global client

    if not API_KEY:
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        print("  Windows: set ANTHROPIC_API_KEY=sk-ant-...")
        print("  Mac/Linux: export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=API_KEY)

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else PDF_PATH

    if not os.path.exists(pdf_path):
        print(f"ERROR: File not found → {pdf_path}")
        sys.exit(1)

    book_title = get_book_title(pdf_path)

    print("=" * 55)
    print(f"  TRAINING DATA GENERATOR")
    print(f"  Book  : {book_title}")
    print(f"  Model : {MODEL}")
    print(f"  Chunks: 200-250 words | Workers: {WORKERS}")
    print("=" * 55)

    progress = load_progress(pdf_path)

    if progress["chunks"]:
        print(f"\nResuming... ({len(progress['done'])}/{len(progress['chunks'])} done)")
        chunks       = progress["chunks"]
        explanations = progress["explanations"]
        done         = set(progress["done"])
    else:
        print("\nExtracting text...")
        text   = extract_text(pdf_path)
        chunks = chunk_text(text)
        if not chunks:
            print("ERROR: No text chunks could be extracted from this PDF.")
            sys.exit(1)
        avg_w  = sum(len(c.split()) for c in chunks) // len(chunks)
        cost   = len(chunks) * 0.0019
        mins   = len(chunks) / RATE_LIMIT
        print(f"Chunks : {len(chunks)} (avg {avg_w} words)")
        print(f"Cost   : ~${cost:.2f}")
        print(f"Time   : ~{mins:.0f} mins")
        print(f"\nTip: Press Ctrl+C anytime — progress is saved, run again to resume.\n")
        explanations = {}
        done         = set()
        save_progress(pdf_path, chunks, explanations, list(done))

    # Find remaining chunks
    remaining = [i for i in range(len(chunks)) if str(i) not in done and i not in done]
    total     = len(chunks)
    completed = threading.Lock()
    count     = [len(done)]

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = {executor.submit(explain_chunk, i, chunks[i], book_title): i
                       for i in remaining}

            for future in as_completed(futures):
                idx, raw, error = future.result()

                if error:
                    print(f"  [{idx+1}/{total}] ERROR: {error}")
                    continue

                parsed = parse_explanation(raw)
                with completed:
                    explanations[str(idx)] = parsed
                    done.add(idx)
                    count[0] += 1
                    print(f"  [{count[0]}/{total}] Done")

                    # Save every 10 chunks
                    if count[0] % 10 == 0:
                        save_progress(pdf_path, chunks, explanations, list(done))
                        pct = (count[0] / total) * 100
                        print(f"  → Saved ({pct:.0f}%)")

    except KeyboardInterrupt:
        print("\n\nStopped. Saving progress...")
        save_progress(pdf_path, chunks, explanations, list(done))
        save_training_data(chunks, explanations, book_title, pdf_path)
        return

    save_progress(pdf_path, chunks, explanations, list(done))
    save_training_data(chunks, explanations, book_title, pdf_path)
    print(f"\nDone! {len(done)}/{total} chunks processed.")


if __name__ == "__main__":
    main()
