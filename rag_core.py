import os
import json
import re
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
load_dotenv(override=True)

# ------------- Config -------------
EMBED_BACKEND = (os.getenv("EMBED_BACKEND", "st") or "st").lower()   # "st" | "bm25"
ST_MODEL = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "book_summaries")
DATA_PATH = os.getenv("BOOKS_JSON", "data/book_summaries.json")
USE_LLM = (os.getenv("USE_LLM", "true").lower().strip() in {"1","true","yes","y"})

# ------------- OpenAI client (pt. chat) -------------
from openai import OpenAI

def _mk_openai() -> OpenAI:
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=base,
        organization=os.getenv("OPENAI_ORG_ID") or os.getenv("OPENAI_ORGANIZATION"),
        project=os.getenv("OPENAI_PROJECT") or os.getenv("OPENAI_PROJECT_ID"),
    )

client = _mk_openai()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")

# ------------- Vector store -------------
import chromadb

# Filtru simplu limbaj nepotrivit
BANNED = {"idiot", "stupid", "prost", "urât", "hate", "kill"}

def _slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")

def load_dataset(path: str = DATA_PATH) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------- BM25 fallback (fără Torch/ONNX) ----------
class _BM25Index:
    def __init__(self, docs: List[str], metas: List[Dict[str, Any]]):
        try:
            from rank_bm25 import BM25Okapi  # light dep
        except ImportError as e:
            raise RuntimeError(
                "BM25 necesită pachetul 'rank-bm25'. Instalează: pip install rank-bm25"
            ) from e
        self._BM25Okapi = BM25Okapi
        self.docs = docs
        self.metas = metas
        self._tok = [self._tokenize(d) for d in docs]
        self._bm = self._BM25Okapi(self._tok)

    @staticmethod
    def _tokenize(s: str) -> List[str]:
        return re.findall(r"[a-zăîâșț0-9]+", s.lower())

    def query(self, q: str, k: int = 3):
        scores = self._bm.get_scores(self._tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:max(1,k)]
        return [(i, scores[i]) for i in order]

class SmartLibrarianRAG:
    def __init__(self, persist_dir: str = PERSIST_DIR, collection_name: str = COLLECTION_NAME):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self._dataset = load_dataset(DATA_PATH)
        self._by_title = {b["title"].lower(): b for b in self._dataset}

        # Construim textul documentelor
        self._documents: List[str] = []
        self._metas: List[Dict[str, Any]] = []
        self._ids: List[str] = []
        for b in self._dataset:
            doc = f"Title: {b['title']}\nThemes: {', '.join(b['themes'])}\nSummary: {b['short_summary']}"
            self._documents.append(doc)
            self._metas.append({"title": b["title"], "themes": ", ".join(b["themes"])})
            self._ids.append(_slugify(b["title"]))

        # Inițializează backendul de embeddings
        self.mode = EMBED_BACKEND
        if self.mode == "st":
            from chromadb.utils import embedding_functions
            try:
                self._st_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=ST_MODEL, normalize_embeddings=True
                )
            except Exception as e:
                # Dacă modelul nu poate fi încărcat (Torch lipsește etc.), trecem pe BM25
                print(f"[warn] Sentence-Transformers indisponibil ({e}); comut pe BM25.")
                self.mode = "bm25"

        # Chroma sau BM25
        if self.mode == "st":
            self.chroma = chromadb.PersistentClient(path=self.persist_dir)
            # IMPORTANT: atașăm embedding_function la colecție (Chroma se ocupă de encodări)
            self.collection = self.chroma.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._st_fn
            )
        else:
            self.chroma = None
            self.collection = None
            self._bm25 = _BM25Index(self._documents, self._metas)

    def is_inappropriate(self, text: str) -> bool:
        t = re.sub(r"[^a-zăîâșț0-9 ]+", " ", text.lower())
        return any(b in t.split() for b in BANNED)

    # ---------- Indexing ----------
    def rebuild_index(self) -> None:
        if self.mode == "st":
            try:
                chroma = chromadb.PersistentClient(path=self.persist_dir)
                try:
                    chroma.delete_collection(name=self.collection_name)
                except Exception:
                    pass
                self.collection = chroma.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=self._st_fn
                )
                self.collection.add(
                    documents=self._documents,
                    metadatas=self._metas,
                    ids=self._ids,
                )
                print("[ok] Index ST + Chroma reconstruit fără onnxruntime.")
            except Exception as e:
                print(f"[warn] Eroare la indexarea ST/Chroma: {e}. Comut pe BM25.")
                self.mode = "bm25"
                self.chroma = None
                self.collection = None
                self._bm25 = _BM25Index(self._documents, self._metas)
        else:
            # BM25 nu are persist implicit aici; (rapid și fără dependențe grele)
            self._bm25 = _BM25Index(self._documents, self._metas)
            print("[ok] Index BM25 (fără Torch/ONNX) reconstruit.")

    # ---------- Retrieval ----------
    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if self.mode == "st":
            res = self.collection.query(
                query_texts=[query],
                n_results=max(1, k),
                include=["documents", "metadatas", "distances", "ids"]
            )
            hits: List[Dict[str, Any]] = []
            if not res or not res.get("ids"):
                return hits
            ids_list = res["ids"][0]
            docs_list = res.get("documents", [[]])[0]
            metas_list = res.get("metadatas", [[]])[0]
            dists_list = res.get("distances", [[]])[0] if res.get("distances") else [None]*len(ids_list)
            for i in range(len(ids_list)):
                hits.append({
                    "id": ids_list[i],
                    "document": docs_list[i],
                    "metadata": metas_list[i],
                    "distance": dists_list[i],
                })
            return hits
        else:
            order = self._bm25.query(query, k=k)
            hits = []
            for idx, score in order:
                hits.append({
                    "id": self._ids[idx],
                    "document": self._documents[idx],
                    "metadata": self._metas[idx],
                    "distance": 1.0 / (1.0 + score) if score is not None else None,
                })
            return hits

    # ---------- Tool ----------
    def get_summary_by_title(self, title: str) -> str:
        b = self._by_title.get(title.lower())
        if not b:
            slug = _slugify(title)
            for key, val in self._by_title.items():
                if _slugify(key) == slug:
                    b = val
                    break
        if not b:
            return "Îmi pare rău, nu am găsit un rezumat complet pentru acest titlu."
        return b["full_summary"]

    # ---------- Fallback fără LLM ----------
    def _fallback_answer_from_hits(self, question: str, hits: List[Dict[str, Any]]) -> Tuple[str, str]:
        if not hits:
            return ("Nu am găsit potriviri în colecție. Poți reformula întrebarea?", "")
        titles = []
        for h in hits[:2]:
            meta = (h.get("metadata") or {})
            t = meta.get("title")
            if t: titles.append(t)
        main = titles[0] if titles else ""
        full = self.get_summary_by_title(main) if main else ""
        recs = "Recomand " + " și ".join(titles) + "." if titles else "Nu am recomandări clare."
        text = f"{recs}\n\n**Rezumat detaliat pentru {main}:**\n{full}" if main else recs
        return (text, main)

    # ---------- Chat orchestration ----------
    def answer(self, question: str, k: int = 3, voice: bool = False) -> Tuple[str, str]:
        if self.is_inappropriate(question):
            polite = "Prefer să păstrez conversația prietenoasă. Te rog reformulează întrebarea fără termeni ofensatori."
            return (polite, "")

        hits = self.retrieve(question, k=k)

        # Dacă nu vrem/nu putem folosi LLM, ieșim pe fallback
        if not USE_LLM:
            return self._fallback_answer_from_hits(question, hits)

        # Construim contextul
        context_blocks: List[str] = []
        for h in hits:
            meta = h.get("metadata", {}) or {}
            title = meta.get("title", "Fără titlu")
            themes_val = meta.get("themes", "")
            themes_str = ", ".join(themes_val) if isinstance(themes_val, list) else (themes_val or "")
            context_blocks.append(f"- {title} :: teme: {themes_str}\n  {h['document']}")
        context_text = "\n".join(context_blocks) if context_blocks else "Nicio potrivire găsită în colecție."

        system_prompt = (
            "Ești Smart Librarian, un asistent care face RAG dintr-o colecție de rezumate de cărți. "
            "1) Citește contextul oferit. 2) Recomandă 1-2 titluri potrivite, cu motivare scurtă. "
            "3) Apoi, dacă se potrivește, cheamă TOOL-UL 'get_summary_by_title' cu titlul principal recomandat "
            "pentru a afișa un rezumat complet. Răspunde concis, în română."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Cererea utilizatorului: {question}"},
            {"role": "system", "content": f"Context RAG:\n{context_text}"},
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_summary_by_title",
                    "description": "Returnează rezumatul complet pentru un titlu exact de carte din baza locală.",
                    "parameters": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}},
                        "required": ["title"]
                    }
                }
            }
        ]

        try:
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=0.3,
                tools=tools,
                tool_choice="auto",
            )
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            called_title = ""

            if getattr(choice.message, "tool_calls", None):
                import json as _json
                for tc in choice.message.tool_calls:
                    if tc.type == "function" and tc.function.name == "get_summary_by_title":
                        args = _json.loads(tc.function.arguments or "{}")
                        title = args.get("title", "")
                        called_title = title
                        full = self.get_summary_by_title(title)

                        messages.append(choice.message)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": "get_summary_by_title",
                            "content": full,
                        })
                        resp2 = client.chat.completions.create(
                            model=CHAT_MODEL, messages=messages, temperature=0.2
                        )
                        content = (resp2.choices[0].message.content or content).strip()

            return (content, called_title)
        except Exception as e:
            # 401 sau alt eșec -> fallback fără LLM
            return self._fallback_answer_from_hits(question, hits)
