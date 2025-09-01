
# Smart Librarian 

A small, friendly app that recommends books and shows a short summary using a tiny RAG pipeline.
It now comes with a clean React frontend and a FastAPI backend. Optional extras: Text-to-Speech, Speech-to-Text, and image generation for a playful “book cover”.

## ⭐ Models used 
- **Chat/GPT:** `gpt-4o-mini` 
- **Embeddings:** `text-embedding-3-small` 

## ✨ What you get

Ask in natural language (e.g. “vreau o carte despre prietenie și magie”)
The app retrieves relevant books and returns:
   1–2 recommendations + a short “why”
   a detailed summary for the top match
   TTS: listen to the answer (local, no API cost)
   STT: speak your question (OpenAI Whisper or local faster-whisper)
   Image Gen: optional generated cover for the recommended book
🔒 Works even without a usable OpenAI chat key: there’s a safe fallback mode that builds the answer from retrieval only.

## 🔧 Requirements

Python 3.10+ (Windows tip: use python -m pip …, not bare pip)
Node 18+ (for the React dev server)
(Optional for STT local) FFmpeg (winget install --id=Gyan.FFmpeg -e)

## 🚀 Quickstart
0) Clone / open the project
cd smart-librarian-rag

1) Python env + dependencies
py -m venv .venv
.venv\Scripts\activate
python -m ensurepip --upgrade
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

2) Configure .env (root)

Minimal, safe defaults (fallback mode):

# RAG behavior
USE_LLM=false            # run without chat model (safe, no 401 surprises)
EMBED_BACKEND=bm25       # light & local

# Optional features (OFF by default)
IMAGE_ENABLED=false
STT_ENABLED=false

# If you have a compatible OpenAI key/endpoint, you can also set:
# OPENAI_API_KEY=sk-...
# OPENAI_BASE_URL=https://api.openai.com/v1   # or your company gateway
# CHAT_MODEL=gpt-4o-mini
# IMAGE_MODEL=gpt-image-1
# STT_MODEL=whisper-1


ℹ️ If your key looks like sk-svcacct-… and you don’t have a company gateway, public endpoints often return 401. Keep USE_LLM=false, IMAGE_ENABLED=false, STT_ENABLED=false and the app will still work.

3) Build (or rebuild) the index
python prep_index.py

4) Start the backend
python run_api.py


Health check: open http://127.0.0.1:8000/api/health → { "ok": true }.

5) Start the React frontend
cd frontend
npm install
echo VITE_API_BASE=http://127.0.0.1:8000 > .env
npm run dev

## 🎤 Speech-to-Text (voice mode)

Local (recommended if you can’t use OpenAI):
   python -m pip install faster-whisper
   winget install --id=Gyan.FFmpeg -e

Then in .env:
   STT_ENABLED=true

## 🧪 Example questions
„Vreau o carte despre libertate și control social.”
„Ce-mi recomanzi dacă iubesc poveștile fantastice?”
„Ce este 1984?”

___________________________________________________
PS. Scripts cheat-sheet (Windows / PowerShell)
# backend
python run_api.py

# frontend
cd frontend
npm run dev

# rebuild index
python prep_index.py
____________________________________________________
