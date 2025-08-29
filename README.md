
# Smart Librarian — AI cu RAG + Tool

Un chatbot care recomandă cărți în funcție de interese, folosind **OpenAI** (model ieftin) + **ChromaDB** pentru RAG și un **tool** (`get_summary_by_title`) pentru rezumatul complet al cărții recomandate. Construit pentru a acoperi cerințele din „Assignment: Smart Librarian – AI cu RAG + Tool Completion”.

## ⭐ Modele folosite (cost redus)
- **Chat/GPT:** `gpt-4o-mini` (rapid & ieftin). Poți schimba cu `gpt-4.1-mini` dacă vrei.
- **Embeddings:** `text-embedding-3-small` (ieftin).

## 📦 Structură
```
smart-librarian-rag/
  data/book_summaries.json
  rag_core.py
  prep_index.py
  app_cli.py
  streamlit_app.py
  README.md
  requirements.txt
  .env.example
  chroma_db/          # se creează la rularea indexării (persist)
```

## 🧰 Cerințe acoperite
- Bază de date de rezumate (≥ 10 cărți) – vezi `data/book_summaries.json`.
- Vector store **ChromaDB** (NU OpenAI vector store) + retriever semantic (embeddings OpenAI).
- Chatbot GPT (CLI + opțional UI Streamlit) care:
  - primește întrebări naturale (ex: „Vreau o carte despre prietenie și magie”),
  - caută în vector store (RAG),
  - răspunde conversațional cu recomandări.
- **Tool `get_summary_by_title(title: str)`** înregistrat ca function-calling: după recomandare, LLM cheamă tool-ul pentru a afișa **rezumatul complet**.
- **Filtru de limbaj nepotrivit (opțional)** – implementat simplu, local.
- **TTS/STT/imagini (opțional)** – nu sunt incluse by default pentru a păstra dependințele minime; pot fi adăugate ușor ulterior.

## 🚀 Instalare & rulare

1. **Python 3.10+** recomandat. Creează un venv și instalează dependențele:
   ```bash
   cd smart-librarian-rag
   py -m venv .venv
   .venv\Scripts\activate # (Windows: .venv\Scripts\activate)
   python -m ensurepip --upgrade
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   
   ```

2. **Config cheie OpenAI**:
   - Copiază `.env.example` în `.env` și pune cheia ta:
     ```env
     OPENAI_API_KEY=sk-...           # cheia ta
     CHAT_MODEL=gpt-4o-mini
     EMBED_MODEL=text-embedding-3-small
     ```
   - Sau setează `OPENAI_API_KEY` în environment.

3. **Construiește indexul ChromaDB** (prima dată sau când modifici `book_summaries.json`):
   ```bash
   python prep_index.py
   ```

4. **Rulează varianta CLI**:
   ```bash
   python app_cli.py
   ```

5. **(Opțional) UI cu Streamlit**:
   ```bash
   streamlit run streamlit_app.py
   ```

## 🧪 Exemple de întrebări
- „Vreau o carte despre libertate și control social.”
- „Ce-mi recomanzi dacă iubesc poveștile fantastice?”
- „Ce este 1984?”

## 🔍 Note despre implementare
- RAG-ul concatenează titlul, temele și rezumatul scurt în documente scurte; embeddings sunt create cu `text-embedding-3-small`. Căutarea folosește similaritatea pe embeddings.
- După generarea unei recomandări, LLM poate chema **automat** tool-ul `get_summary_by_title` cu titlul ales; codul execută funcția local și retrimite rezultatul către model pentru formatarea finală.
- Modelul **low-cost** pentru chat este `gpt-4o-mini`, ușor de schimbat via env-var.

## ❗ Probleme comune
- Dacă primești eroare de autorizare: verifică `OPENAI_API_KEY`.
- Dacă nu se găsesc rezultate: rulează `python prep_index.py` după ce ai modificat dataset-ul.

## 📄 Licență
MIT — folosește, modifică și distribuie liber.
