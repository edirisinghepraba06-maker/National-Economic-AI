"""
rag.py - "document retrieval".

RAG = Retrieval-Augmented Generation.  Step 1 (this file) finds the pieces of
policy documents most related to a question.  Step 2 (ai_engine.py) gives
those pieces to the language model so its answer is grounded in real documents.

We use TF-IDF + cosine similarity from scikit-learn: simple vector search with
no extra services.  Swap in pgvector / embeddings later without changing callers.
"""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DocumentIndex:
    def __init__(self, docs_dir: Path):
        self.chunks: list[dict] = []          # {"source": file name, "text": paragraph}
        self._load(docs_dir)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        if self.chunks:
            self.matrix = self.vectorizer.fit_transform(c["text"] for c in self.chunks)

    def _load(self, docs_dir: Path):
        for path in sorted(Path(docs_dir).glob("*.*")):
            if path.suffix.lower() not in {".txt", ".md"}:
                continue    # add .pdf / .docx readers here later
            text = path.read_text(encoding="utf-8")
            for paragraph in text.split("\n\n"):
                paragraph = paragraph.strip()
                if len(paragraph) > 30:
                    self.chunks.append({"source": path.name, "text": paragraph})

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the top_k most relevant paragraphs."""
        if self.matrix is None:
            return []
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        best = scores.argsort()[::-1][:top_k]
        return [self.chunks[i] | {"score": round(float(scores[i]), 3)} for i in best if scores[i] > 0]
