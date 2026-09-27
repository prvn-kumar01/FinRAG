"""BM25 keyword retriever for FinRAG-Eval Lab.

Implements sparse keyword matching using BM25Okapi from rank_bm25, with
pickle-based persistence and post-retrieval metadata filtering.
"""
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from config.settings import VECTORSTORES_DIR
from src import logger
from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import BaseRetriever, SearchResult


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text for BM25 indexing.

    Preserves financial terms like $391,035 and percentages like 18.4%.
    Lowercases all tokens for case-insensitive matching.
    """
    # Keep alphanumeric, dollar signs, periods in numbers, commas in numbers, percentages
    tokens = re.findall(r"[\$]?[\d,]+\.?\d*%?|\w+", text.lower())
    return [t for t in tokens if len(t) >= 1]


class BM25Retriever(BaseRetriever):
    """BM25Okapi-based sparse keyword retriever.

    Advantages over dense retrieval:
    - Exact financial terms: "$391,035", "Item 7", "10-K"
    - Ticker symbols and company names
    - Specific section references and regulatory terms
    """

    def __init__(
        self,
        collection_name: str = "v2_hybrid",
        persist_dir: Optional[Path] = None,
    ):
        self.collection_name = collection_name
        self.persist_dir = Path(persist_dir or (VECTORSTORES_DIR / collection_name / "bm25"))
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self._chunk_ids: List[str] = []
        self._chunk_texts: List[str] = []
        self._chunk_metadatas: List[Dict[str, Any]] = []

    def build_index(self, chunks: List[Chunk]) -> None:
        """Build BM25 index from chunks and persist to disk."""
        if not chunks:
            logger.warning("No chunks provided to BM25Retriever.build_index.")
            return

        logger.info(
            f"Building BM25 index '{self.collection_name}' for {len(chunks)} chunks..."
        )

        self.chunks = chunks
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._chunk_texts = [c.text for c in chunks]
        self._chunk_metadatas = [c.metadata for c in chunks]

        # Tokenize all chunks
        tokenized_corpus = [tokenize_for_bm25(text) for text in self._chunk_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Persist to disk
        self._save_index()

        logger.info(
            f"BM25 index '{self.collection_name}' built and persisted at {self.persist_dir} "
            f"(total items: {len(chunks)})."
        )

    def _save_index(self) -> None:
        """Persist BM25 index data to disk using pickle."""
        index_data = {
            "bm25": self.bm25,
            "chunk_ids": self._chunk_ids,
            "chunk_texts": self._chunk_texts,
            "chunk_metadatas": self._chunk_metadatas,
        }
        index_path = self.persist_dir / "bm25_index.pkl"
        with open(index_path, "wb") as f:
            pickle.dump(index_data, f)
        logger.debug(f"Saved BM25 index to {index_path}")

    def load_index(self) -> bool:
        """Load BM25 index from disk. Returns True if successful."""
        index_path = self.persist_dir / "bm25_index.pkl"
        if not index_path.exists():
            return False

        try:
            with open(index_path, "rb") as f:
                index_data = pickle.load(f)

            self.bm25 = index_data["bm25"]
            self._chunk_ids = index_data["chunk_ids"]
            self._chunk_texts = index_data["chunk_texts"]
            self._chunk_metadatas = index_data["chunk_metadatas"]

            logger.info(
                f"Loaded BM25 index '{self.collection_name}' with {len(self._chunk_ids)} items."
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load BM25 index: {e}")
            return False

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve top_k matching chunks using BM25 keyword scoring."""
        if not query.strip() or self.bm25 is None:
            return []

        tokenized_query = tokenize_for_bm25(query)
        if not tokenized_query:
            return []

        # Get BM25 scores for all documents
        raw_scores = self.bm25.get_scores(tokenized_query)

        # Apply metadata filtering (post-retrieval)
        candidate_indices = list(range(len(self._chunk_ids)))
        if filter_metadata:
            candidate_indices = [
                i
                for i in candidate_indices
                if all(
                    self._chunk_metadatas[i].get(k) == v
                    for k, v in filter_metadata.items()
                )
            ]

        if not candidate_indices:
            return []

        # Get scores for valid candidates
        candidate_scores = [(i, raw_scores[i]) for i in candidate_indices]
        # Sort by score descending
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = candidate_scores[:top_k]

        # Normalize scores to [0, 1] using min-max scaling
        if top_candidates:
            scores = [s for _, s in top_candidates]
            max_score = max(scores) if max(scores) > 0 else 1.0
            min_score = min(scores)
            score_range = max_score - min_score if max_score != min_score else 1.0
        else:
            max_score = 1.0
            score_range = 1.0
            min_score = 0.0

        search_results: List[SearchResult] = []
        for rank, (idx, raw_score) in enumerate(top_candidates, 1):
            # Normalize to [0, 1]
            normalized_score = (raw_score - min_score) / score_range if score_range > 0 else 0.0
            normalized_score = max(0.0, min(1.0, normalized_score))

            search_results.append(
                SearchResult(
                    chunk_id=self._chunk_ids[idx],
                    text=self._chunk_texts[idx],
                    score=normalized_score,
                    metadata=self._chunk_metadatas[idx],
                    rank=rank,
                )
            )

        return search_results
