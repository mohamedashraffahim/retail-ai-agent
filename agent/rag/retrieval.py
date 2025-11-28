# agent/rag/retrieval.py
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


@dataclass
class DocChunk:
    id: str           # e.g. "product_policy.md::chunk0"
    source: str       # filename
    content: str
    score: float = 0.0


class TfidfRetriever:
    def __init__(self, docs_dir: str = "docs", chunk_size: int = 512):
        self.docs_dir = Path(docs_dir)
        self.chunk_size = chunk_size
        self.chunks: List[DocChunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        texts = []
        ids = []

        for fname in os.listdir(self.docs_dir):
            if not fname.endswith(".md"):
                continue
            path = self.docs_dir / fname
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()

            # Simple paragraph-level chunking
            paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
            for idx, para in enumerate(paragraphs):
                chunk_id = f"{fname}::chunk{idx}"
                self.chunks.append(DocChunk(
                    id=chunk_id,
                    source=fname,
                    content=para,
                    score=0.0,
                ))
                texts.append(para)
                ids.append(chunk_id)

        if not texts:
            raise RuntimeError(f"No markdown docs found in {self.docs_dir}")

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(texts)
        self._chunk_ids = ids

    def retrieve(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("Retriever not initialized")

        q_vec = self.vectorizer.transform([query])
        scores = (q_vec @ self.matrix.T).toarray()[0]
        top_idx = np.argsort(scores)[::-1][:k]

        results: List[Dict[str, Any]] = []
        for idx in top_idx:
            chunk = self.chunks[idx]
            score = float(scores[idx])
            chunk.score = score
            results.append({
                "id": chunk.id,
                "source": chunk.source,
                "content": chunk.content,
                "score": score,
            })
        return results
