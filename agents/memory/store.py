from typing import List, Dict
import chromadb
from chromadb.utils import embedding_functions


class VectorStore:
    def __init__(self, persist_directory: str, collection_name: str = "policy"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=ef,
        )

    def add_documents(self, documents: List[Dict[str, str]]) -> None:
        self.collection.add(
            ids=[d["id"] for d in documents],
            documents=[d["text"] for d in documents],
        )

    def query(self, query_text: str, n_results: int = 3) -> List[str]:
        if not query_text.strip():
            return []
        count = self.collection.count()
        if count == 0:
            return []
        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(n_results, count),
        )
        return results["documents"][0] if results["documents"] else []
