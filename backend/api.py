import os, base64, tempfile
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from faster_whisper import WhisperModel
from dotenv import load_dotenv
load_dotenv(override=True)
IMAGE_ENABLED = os.getenv("IMAGE_ENABLED", "false").lower() in {"1","true","yes","y"}
STT_ENABLED   = os.getenv("STT_ENABLED",   "false").lower() in {"1","true","yes","y"}



from openai import OpenAI
from rag_core import SmartLibrarianRAG, load_dataset

client = OpenAI()
app = FastAPI(title="Smart Librarian API", version="1.0")

# Permite UI-ul local
origins = [o.strip() for o in os.getenv("FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = SmartLibrarianRAG()

class AskBody(BaseModel):
    question: str
    gen_image: bool | None = False

@app.get("/api/health")
def health():
    return {"ok": True}

@app.post("/api/reindex")
def reindex():
    engine.rebuild_index()
    return {"status": "ok"}

@app.post("/api/ask")
def ask(body: AskBody):
    # răspuns de bază robust
    base = {"answer": "", "title": ""}

    try:
        answer, title = engine.answer(body.question, k=3)
        resp = {"answer": answer or "", "title": title or ""}
    except Exception:
        # nu aruncăm 500 – trimitem payload minim ca să nu rupem UI-ul
        return JSONResponse({**base, "error": "engine_failed"})

    # Image Gen (opțional, controlat din .env)
    if IMAGE_ENABLED and body.gen_image and resp["title"]:
        try:
            themes = ""
            for b in load_dataset():
                if b["title"].lower() == resp["title"].lower():
                    themes = ", ".join(b.get("themes", []))
                    break
            prompt = (
                f"Design a book cover-style image for the book '{resp['title']}'. "
                f"Emphasize these themes: {themes}. "
                f"Layout: centered blank title area, bold focal illustration, minimalist, no text."
            )
            img = client.images.generate(
                model=os.getenv("IMAGE_MODEL", "gpt-image-1"),
                prompt=prompt,
                size=os.getenv("IMAGE_SIZE", "1024x1024"),
                n=1,
            )
            import base64 as _b64
            png = _b64.b64decode(img.data[0].b64_json)
            resp["image_base64"] = "data:image/png;base64," + _b64.b64encode(png).decode("utf-8")
        except Exception:
            # ținem UI-ul curat, fără 401/stacktrace
            resp["image_error"] = "generation_failed"
    elif body.gen_image and not IMAGE_ENABLED:
        resp["image_disabled"] = True

    return JSONResponse(resp)

@app.post("/api/tts")
def tts(text: str = Form(...)):
    # TTS local -> WAV stream
    try:
        import pyttsx3
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            path = tmp.name
        eng = pyttsx3.init()
        eng.save_to_file(text, path)
        eng.runAndWait()
        def it():
            with open(path, "rb") as f:
                yield from f
        return StreamingResponse(it(), media_type="audio/wav")
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

_whisper = None
def _get_whisper():
    global _whisper
    if _whisper is None:
        _whisper = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper

@app.post("/api/stt")
async def stt(file: UploadFile = File(...)):
    try:
        buf = await file.read()
        import tempfile, os
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(buf)
            path = tmp.name
        model = _get_whisper()
        segments, _info = model.transcribe(path, beam_size=1)
        text = " ".join(seg.text for seg in segments).strip()
        try: os.remove(path)
        except: pass
        return {"text": text}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)