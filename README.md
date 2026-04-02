# DeepRead — AI-Powered Book Explanation System

A specialized LLM fine-tuned to explain complex literary and philosophical passages across 4 structured layers: **Simple summary**, **Deep analysis**, **Real-world example**, and **Book context**.

![Book Teacher UI](frontend/src/assets/hero.png)

---

## How It Works

```
40 Books (PDFs)
     │
     ▼
main.py ──► Claude Haiku API ──► 30,361 training examples (JSONL)
     │
     ▼
colab_train.py ──► QLoRA fine-tune Qwen2.5-1.5B on Kaggle T4 GPU
     │
     ▼
merge_model.py ──► Merge LoRA adapter into base model
     │
     ▼
llama.cpp convert ──► book_explainer.gguf (1.6 GB, Q4 quantized)
     │
     ▼
Ollama (local) ──► Flask API ──► React Web App
```

### Analysis Format
Every passage gets explained in 4 layers:
- **SIMPLE** — Plain-language summary
- **DEEP** — Thematic and philosophical analysis
- **EXAMPLE** — Real-world analogy
- **CONTEXT** — How it fits in the book

---

## Tech Stack

**ML Pipeline:** Python · PyTorch · HuggingFace Transformers · PEFT (QLoRA) · Unsloth · llama.cpp  
**Inference:** Ollama · GGUF quantization  
**Backend:** Flask · pdfplumber  
**Frontend:** React (Vite) · jsPDF

---

## Setup

### Prerequisites
- [Ollama](https://ollama.com) installed
- Python 3.10+
- Node.js 18+

### 1. Get the model
Download `book_explainer.gguf` from HuggingFace (link below) and place it in the project root.

### 2. Create the Ollama model
```bash
ollama create book-explainer -f Modelfile
```

### 3. Start the backend
```bash
cd backend
pip install -r requirements.txt
python app.py
```

### 4. Start the frontend
```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173), upload a PDF, and click **Analyse Book**.

---

## Training Pipeline

| Step | Script | Description |
|------|--------|-------------|
| Data generation | `main.py` | Calls Claude Haiku API on passages from 40 books |
| Merge data | `merge.py` | Combines 40 JSONL files into `training_data_final.jsonl` |
| Fine-tune | `colab_train.py` | QLoRA training on Kaggle T4 GPU via Unsloth |
| Merge adapter | `merge_model.py` | Merges LoRA weights into base Qwen2.5-1.5B |
| Quantize | llama.cpp | Converts to Q4_K_M GGUF for local inference |
| Evaluate | `evaluate_model.py` | Tests model output quality |

**Training data:** 30,361 examples from 40 books  
**Base model:** Qwen2.5-1.5B-Instruct  
**Method:** QLoRA (r=16, alpha=32)  
**Training time:** ~2 hours on Kaggle T4 GPU

---

## Project Structure

```
book-teacher/
├── main.py               # Training data generation (Claude Haiku API)
├── merge.py              # Merge JSONL training files
├── merge_model.py        # Merge LoRA adapter into base model
├── colab_train.py        # QLoRA fine-tuning script (Kaggle/Colab)
├── evaluate_model.py     # Model evaluation
├── test_model.py         # Quick model test
├── Modelfile             # Ollama model config
├── backend/
│   ├── app.py            # Flask API (PDF extraction + Ollama calls)
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── App.jsx       # Main React component
    │   └── App.css       # Dark theme styles
    └── package.json
```
