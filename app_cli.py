import os
import argparse
from openai import OpenAI
from rag_core import SmartLibrarianRAG, load_dataset

client = OpenAI()

# --- TTS local (Windows SAPI5 via pyttsx3) ---
def tts_save(text: str, out_path: str) -> str:
    import pyttsx3
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    eng = pyttsx3.init()
    eng.save_to_file(text, out_path)
    eng.runAndWait()
    return out_path

# --- STT (OpenAI) din fișier audio ---
def stt_transcribe(file_path: str, model: str | None = None) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    model = model or os.getenv("STT_MODEL", "whisper-1")
    with open(file_path, "rb") as f:
        resp = client.audio.transcriptions.create(model=model, file=f)
    return resp.text if hasattr(resp, "text") else str(resp)

# --- Generare imagine pentru cartea recomandată ---
def generate_book_image(title: str, themes: str, out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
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
    import base64
    png = base64.b64decode(resp.data[0].b64_json)
    with open(out_path, "wb") as f:
        f.write(png)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Smart Librarian (CLI) — RAG + Tool")
    parser.add_argument("--tts", action="store_true", help="După răspuns, salvează audio (TTS local).")
    parser.add_argument("--voice-file", type=str, help="Transcrie întrebarea dintr-un fișier audio.")
    parser.add_argument("--gen-image", action="store_true", help="Generează o imagine pentru titlul recomandat.")
    parser.add_argument("--outdir", type=str, default="outputs", help="Folder pentru fișierele generate.")
    args = parser.parse_args()

    print("Smart Librarian (CLI) — RAG + Tool (get_summary_by_title)")
    print("Scrie o întrebare (ex: 'Vreau o carte despre prietenie și magie'). Tastează 'exit' pentru a ieși.\n")

    engine = SmartLibrarianRAG()
    os.makedirs(args.outdir, exist_ok=True)

    # one-shot STT dacă ai trecut fișier audio
    if args.voice_file:
        try:
            q = stt_transcribe(args.voice_file)
            print(f"[Voice->Text] {q}")
            answer, title = engine.answer(q, k=3)
            print("\n--- Răspuns ---")
            print(answer)
            print("---------------\n")
            if args.tts:
                audio_path = os.path.join(args.outdir, "answer.wav")
                tts_save(answer, audio_path)
                print(f"[TTS] Audio salvat la: {audio_path}")
            if args.gen_image and title:
                themes = ""
                for b in load_dataset():
                    if b["title"].lower() == title.lower():
                        themes = ", ".join(b.get("themes", []))
                        break
                img_path = os.path.join(args.outdir, f"{title.replace(' ', '_')}.png")
                generate_book_image(title, themes, img_path)
                print(f"[IMG] Imagine generată la: {img_path}")
        except Exception as e:
            print(f"[STT] Eroare: {e}")

    # buclă interactivă
    while True:
        q = input("Tu: ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        answer, title = engine.answer(q, k=3)
        print("\n--- Răspuns ---")
        print(answer)
        print("---------------\n")

        if args.tts:
            try:
                audio_path = os.path.join(args.outdir, "answer.wav")
                tts_save(answer, audio_path)
                print(f"[TTS] Audio salvat la: {audio_path}")
            except Exception as e:
                print(f"[TTS] Eroare: {e}")

        if args.gen_image and title:
            try:
                themes = ""
                for b in load_dataset():
                    if b["title"].lower() == title.lower():
                        themes = ", ".join(b.get("themes", []))
                        break
                img_path = os.path.join(args.outdir, f"{title.replace(' ', '_')}.png")
                generate_book_image(title, themes, img_path)
                print(f"[IMG] Imagine generată la: {img_path}")
            except Exception as e:
                print(f"[IMG] Eroare generare imagine: {e}")


if __name__ == "__main__":
    main()
