
from rag_core import SmartLibrarianRAG

if __name__ == "__main__":
    engine = SmartLibrarianRAG()
    engine.rebuild_index()
    print("✅ Index reconstruit în ChromaDB (folderul 'chroma_db').")
