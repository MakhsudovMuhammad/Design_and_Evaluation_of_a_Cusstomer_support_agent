import re
import tempfile
import warnings
from typing import Optional
from agents.memory.store import VectorStore


class PolicyRetriever:
    """Chunks a policy wiki into ChromaDB and retrieves relevant sections per query."""

    def __init__(self, persist_directory: Optional[str] = None):
        if persist_directory is None:
            # Temp dir intentionally not cleaned up; OS clears /tmp on reboot.
            self._tmpdir = tempfile.mkdtemp()
            persist_directory = self._tmpdir
        self.store = VectorStore(persist_directory=persist_directory)
        self._indexed = False

    def index_wiki(self, wiki_text: str, chunk_size: int = 300) -> None:
        chunks = self._chunk_wiki(wiki_text, chunk_size)
        self.store.add_documents([
            {"id": f"chunk_{i}", "text": chunk}
            for i, chunk in enumerate(chunks)
        ])
        self._indexed = True

    def retrieve(self, query: str, n_results: int = 3) -> str:
        if not self._indexed or not query.strip():
            if not self._indexed and query.strip():
                warnings.warn("retrieve() called before index_wiki()", stacklevel=2)
            return ""
        results = self.store.query(query, n_results=n_results)
        return "\n\n".join(results)

    def _chunk_wiki(self, text: str, chunk_size: int) -> list:
        sections = re.split(r"(?=^#{1,3} )", text, flags=re.MULTILINE)
        chunks = []
        for section in sections:
            if len(section) <= chunk_size:
                if section.strip():
                    chunks.append(section.strip())
            else:
                sentences = re.split(r"(?<=[.!?])\s+", section)
                current = ""
                for sentence in sentences:
                    if len(current) + len(sentence) > chunk_size and current:
                        chunks.append(current.strip())
                        current = sentence
                    else:
                        # Note: a single sentence longer than chunk_size will exceed the
                        # limit intentionally — it is emitted as-is rather than truncated.
                        current = current + " " + sentence if current else sentence
                if current.strip():
                    chunks.append(current.strip())
        return chunks
