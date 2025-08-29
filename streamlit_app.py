import os
import streamlit as st
from openai import OpenAI
from rag_core import SmartLibrarianRAG, load_dataset

client = OpenAI()

st.set_page_config(page_title="Smart Librarian — RAG", page_icon="📚")
st.title("📚 Smart Librarian — RAG + Tool")
st.caption("OpenAI + ChromaDB • model low-cost • tool calling • TTS • STT (upload) • Image Gen")

with st.sidebar:
    st.header("Setări")
    model = st.text_input("CHAT_MODEL", value=os.environ.get("CHAT_MODEL", "gpt-4o-mini"))
    embed = st.text_input("EMBED_MODEL", value=os.environ.get("EMBED_MODEL", "text-embedding-3-small"))
    st.divider()
    tts_enable = st.toggle("🔊 Generează audio (TTS) la răspuns", value=False)
    stt_enable = st.toggle("🎤 Voice mode (STT din fișier audio)", value=False)
    img_enable = st.toggle("🖼️ Generează imagine pentru cartea recomandată", value=False)
    outdir = st.text_input("Folder output (audio/imagine):", value="outputs")
    if st.button("Reconstruiește indexul"):
        engine = SmartLibrarianRAG()
        engine.rebuild_index()
        st.success("Index reconstruit.")

if "engine" not in st.session_state:
    st.session_state.engine = SmartLibrarianRAG()

st.write("Exemple:")
st.code("Vreau o carte despre libertate și control social.\nCe-mi recomanzi dacă iubesc poveștile fantastice?\nCe este 1984?")

q = st.text_input("Întreabă-l pe bibliotecar:", value="", placeholder="ex: Vreau o carte despre prietenie și magie")

uploaded_audio = None
if stt_enable:
    st.markdown("Încarcă un fișier audio (wav/mp3/m4a) pentru transcriere:")
    uploaded_audio = st.file_uploader("Fișier audio", type=["wav", "mp3", "m4a"], accept_multiple_files=False)

def stt_transcribe(file_bytes: bytes, filename: str) -> str:
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix="."+filename.split(".")[-1]) as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        path = tmp.name
    with open(path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model=os.getenv("STT_MODEL", "whisper-1"),
            file=f,
        )
    return resp.text if hasattr(resp, "text") else str(resp)

def tts_save(text: str, out_path: str) -> str:
    import pyttsx3
    import pathlib
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    eng = pyttsx3.init()
    eng.save_to_file(text, out_path)
    eng.runAndWait()
    return out_path

def generate_book_image(title: str, themes: str, out_path: str) -> str:
    import base64, pathlib
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    prompt = (
        f"Design a book cover-style image for the book '{title}'. "
        f"Emphasize these themes: {themes}. "
        f"Layout: centered blank title area, bold focal illustration, minimalist, no text."
    )
    resp = client.images.generate(
        model=os.getenv("IMAGE_MODEL", "gpt-image-1"),
        prompt=prompt,
        size=os.getenv("IMAGE_SIZE", "1024x1024"),
        n=1,
    )
    png = base64.b64decode(resp.data[0].b64_json)
    with open(out_path, "wb") as f:
        f.write(png)
    return out_path

if st.button("Recomandă"):
    # STT din upload
    if stt_enable and uploaded_audio is not None:
        try:
            q = stt_transcribe(uploaded_audio.getvalue(), uploaded_audio.name)
            st.info(f"Transcris din audio: {q}")
        except Exception as e:
            st.error(f"STT a eșuat: {e}")

    if not q.strip():
        st.warning("Te rog scrie o întrebare sau încarcă un fișier audio.")
    else:
        answer, title = st.session_state.engine.answer(q, k=3)
        st.markdown("### Răspuns")
        st.write(answer)

        # TTS
        if tts_enable:
            try:
                audio_path = os.path.join(outdir, "answer.wav")
                tts_save(answer, audio_path)
                st.audio(audio_path)
                st.success(f"Audio salvat la: {audio_path}")
            except Exception as e:
                st.error(f"Eroare TTS: {e}")

        # Image Gen
        if img_enable and title:
            try:
                themes = ""
                for b in load_dataset():
                    if b["title"].lower() == title.lower():
                        themes = ", ".join(b.get("themes", []))
                        break
                img_path = os.path.join(outdir, f"{title.replace(' ', '_')}.png")
                generate_book_image(title, themes, img_path)
                st.image(img_path, caption=f"Imagine generată pentru: {title}", use_column_width=True)
                st.success(f"Imagine salvată la: {img_path}")
            except Exception as e:
                st.error(f"Eroare generare imagine: {e}")
