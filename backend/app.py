from flask import Flask, request, jsonify
from flask_cors import CORS
import pdfplumber
import requests
import re
import io

app = Flask(__name__)
CORS(app)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "book-explainer"


def extract_text(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def clean_text(text):
    # Fix hyphenated line breaks (e.g. "be-\ncome" → "become")
    text = re.sub(r'-\n(\w)', r'\1', text)
    # Remove page numbers (standalone numbers on a line)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    # Normalize multiple spaces
    text = re.sub(r'  +', ' ', text)
    # Normalize multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def split_into_sentences(text):
    # Split on sentence endings followed by capital letter
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text, min_words=150, max_words=250):
    text = clean_text(text)

    # Try splitting by double newlines first (proper paragraphs)
    paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 30]

    # If too few paragraphs, try single newlines
    if len(paragraphs) < 5:
        paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 30]

    # If still too few, split by sentences
    if len(paragraphs) < 5:
        paragraphs = split_into_sentences(text)

    chunks = []
    current_words = []
    current_count = 0

    for para in paragraphs:
        para_words = para.split()
        para_count = len(para_words)

        # Skip very short lines (headers, page numbers, etc.)
        if para_count < 5:
            continue

        # If adding this paragraph exceeds max, save current and start new
        if current_count + para_count > max_words and current_count >= min_words:
            chunk_text_str = ' '.join(current_words)
            # Ensure chunk ends at a sentence boundary
            last_period = max(
                chunk_text_str.rfind('.'),
                chunk_text_str.rfind('!'),
                chunk_text_str.rfind('?')
            )
            if last_period > len(chunk_text_str) * 0.5:
                # Good sentence boundary found — split there
                remainder = chunk_text_str[last_period + 1:].strip()
                chunk_text_str = chunk_text_str[:last_period + 1].strip()
                chunks.append(chunk_text_str)
                current_words = remainder.split() if remainder else []
                current_count = len(current_words)
            else:
                chunks.append(chunk_text_str)
                current_words = []
                current_count = 0

            current_words.extend(para_words)
            current_count += para_count
        else:
            current_words.extend(para_words)
            current_count += para_count

    # Add remaining text
    if current_words and current_count >= 40:
        chunks.append(' '.join(current_words))

    # Filter out chunks that are too short
    return [c for c in chunks if len(c.split()) >= 40]


def analyse_chunk(passage, book_name):
    prompt = f"Book: {book_name}\n\nExplain this passage:\n{passage}"
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
        }, timeout=300)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.Timeout:
        return "Error: Model took too long to respond."
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama."
    except Exception as e:
        return f"Error: {str(e)}"


@app.route('/health/ollama', methods=['GET'])
def health_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            return jsonify({"status": "ok"})
    except Exception:
        pass
    return jsonify({"status": "unreachable"}), 503


@app.route('/analyse', methods=['POST'])
def analyse():
    if 'pdf' not in request.files:
        return jsonify({"error": "No PDF uploaded"}), 400

    pdf_file  = request.files['pdf']
    book_name = request.form.get('book_name', 'Unknown Book').strip() or 'Unknown Book'

    try:
        max_chunks = int(request.form.get('max_chunks', 10))
        if max_chunks < 1:
            max_chunks = 1
        elif max_chunks > 100:
            max_chunks = 100
    except (ValueError, TypeError):
        return jsonify({"error": "max_chunks must be a number between 1 and 100"}), 400

    # Check Ollama is reachable before processing
    try:
        ping = requests.get("http://localhost:11434/api/tags", timeout=3)
        if ping.status_code != 200:
            raise ConnectionError()
    except Exception:
        return jsonify({"error": "Ollama is not running. Start it with: ollama serve"}), 503

    pdf_bytes = pdf_file.read()

    try:
        text   = extract_text(io.BytesIO(pdf_bytes))
        if not text or len(text.strip()) < 100:
            return jsonify({"error": "Could not extract text from PDF. The file may be scanned or image-based."}), 400

        chunks  = chunk_text(text)
        total   = len(chunks)
        chunks  = chunks[:max_chunks]
        results = []

        for i, chunk in enumerate(chunks):
            analysis = analyse_chunk(chunk, book_name)
            results.append({
                'index'   : i + 1,
                'total'   : total,
                'passage' : chunk,
                'analysis': analysis,
            })

        return jsonify({"status": "done", "results": results, "total_in_book": total})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
