"""Cross-Encoder Reranker module for Phase 4.

Uses a cross-encoder model to jointly encode (query, candidate_passage) pairs
via full cross-attention, re-ranking candidate documents to maximize precision at top-k.
"""
from typing import Any, Dict, List, Optional, Union

from config.settings import RERANK_TOP_K, RERANKER_BATCH_SIZE, RERANKER_MODEL
from src import logger
from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import SearchResult


class CrossEncoderReranker:
    """Re-ranks retrieved candidates using a CrossEncoder transformer model."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
        batch_size: int = RERANKER_BATCH_SIZE,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    @property
    def model(self):
        """Lazy loader for the CrossEncoder model."""
        if self._model is None:
            logger.info(f"Loading CrossEncoder model '{self.model_name}'...")
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
            )
            logger.info(f"CrossEncoder '{self.model_name}' successfully loaded.")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Union[SearchResult, Dict[str, Any], Chunk]],
        top_k: int = RERANK_TOP_K,
    ) -> List[SearchResult]:
        """Re-rank candidate documents against the query.

        Args:
            query: The user query string.
            candidates: Retrieved candidate documents (SearchResults, dicts, or Chunks).
            top_k: Number of highest-ranked results to return.

        Returns:
            Sorted list of SearchResult objects ordered by cross-encoder score descending.
        """
        if not candidates:
            return []

        # Convert heterogeneous candidate items to normalized tuples
        parsed_candidates: List[Dict[str, Any]] = []
        for item in candidates:
            if isinstance(item, SearchResult):
                parsed_candidates.append(
                    {
                        "chunk_id": item.chunk_id,
                        "text": item.text,
                        "metadata": item.metadata,
                        "original_score": item.score,
                    }
                )
            elif isinstance(item, Chunk):
                parsed_candidates.append(
                    {
                        "chunk_id": item.chunk_id,
                        "text": item.text,
                        "metadata": item.metadata,
                        "original_score": 0.0,
                    }
                )
            elif isinstance(item, dict):
                parsed_candidates.append(
                    {
                        "chunk_id": item.get("chunk_id", str(item.get("id", ""))),
                        "text": item.get("text", ""),
                        "metadata": item.get("metadata", {}),
                        "original_score": float(item.get("score", 0.0)),
                    }
                )

        # Form (query, passage) pairs
        pairs = [(query, cand["text"]) for cand in parsed_candidates]

        try:
            scores = self.model.predict(pairs, batch_size=self.batch_size)
        except Exception as e:
            logger.error(f"Error during CrossEncoder prediction: {e}. Falling back to original order.")
            return [
                SearchResult(
                    chunk_id=cand["chunk_id"],
                    text=cand["text"],
                    score=cand["original_score"],
                    metadata=cand["metadata"],
                    rank=i + 1,
                )
                for i, cand in enumerate(parsed_candidates[:top_k])
            ]

        # Attach cross-encoder scores and sort
        scored_candidates: List[SearchResult] = []
        for cand, score in zip(parsed_candidates, scores):
            # Update metadata with original retrieval score and rerank score
            updated_meta = dict(cand["metadata"])
            updated_meta["original_score"] = cand["original_score"]
            updated_meta["rerank_score"] = float(score)

            scored_candidates.append(
                SearchResult(
                    chunk_id=cand["chunk_id"],
                    text=cand["text"],
                    score=float(score),
                    metadata=updated_meta,
                )
            )

        # Sort descending by cross-encoder score
        scored_candidates.sort(key=lambda x: x.score, reverse=True)

        # Assign updated rank numbers
        final_results = scored_candidates[:top_k]
        for rank, res in enumerate(final_results, 1):
            res.rank = rank

        return final_results
