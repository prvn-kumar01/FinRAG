"""Hybrid retriever combining Dense + BM25 with Reciprocal Rank Fusion (RRF).

Merges results from a DenseRetriever (semantic similarity) and BM25Retriever
(keyword matching) using RRF scoring to get the best of both worlds.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DEFAULT_TOP_K, EMBEDDING_MODEL, RRF_K, VECTORSTORES_DIR
from src import logger
from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import BaseRetriever, SearchResult
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever


def reciprocal_rank_fusion(
    result_lists: List[List[SearchResult]],
    k: int = 60,
) -> List[SearchResult]:
    """Combine multiple ranked result lists using Reciprocal Rank Fusion.

    RRF_score(d) = Σ  1 / (k + rank_i(d))    for each result list i

    Args:
        result_lists: List of ranked SearchResult lists from different retrievers.
        k: Smoothing constant (default=60). Prevents top items from one
           retriever from completely dominating the fused ranking.

    Returns:
        Merged and re-ranked list of SearchResults with RRF scores.
    """
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, SearchResult] = {}

    for results in result_lists:
        for rank, result in enumerate(results, 1):
            chunk_id = result.chunk_id
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

            # Keep the result with the highest original score if seen from multiple retrievers
            if chunk_id not in doc_map or result.score > doc_map[chunk_id].score:
                doc_map[chunk_id] = result

    # Sort by RRF score descending
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    fused_results: List[SearchResult] = []
    for new_rank, chunk_id in enumerate(sorted_ids, 1):
        original = doc_map[chunk_id]
        fused_results.append(
            SearchResult(
                chunk_id=chunk_id,
                text=original.text,
                score=rrf_scores[chunk_id],
                metadata=original.metadata,
                rank=new_rank,
            )
        )

    return fused_results


class HybridRetriever(BaseRetriever):
    """Combines DenseRetriever and BM25Retriever using Reciprocal Rank Fusion.

    Each query is run through both retrievers (with over-retrieval), and the
    results are merged using RRF to produce a unified ranked list that captures
    both semantic similarity and exact keyword matching.
    """

    def __init__(
        self,
        collection_name: str = "v2_hybrid",
        model_name: str = EMBEDDING_MODEL,
        rrf_k: int = RRF_K,
        persist_dir: Optional[Path] = None,
    ):
        self.collection_name = collection_name
        self.rrf_k = rrf_k

        base_dir = Path(persist_dir or (VECTORSTORES_DIR / collection_name))

        self.dense_retriever = DenseRetriever(
            collection_name=collection_name,
            model_name=model_name,
            persist_dir=base_dir / "dense",
        )
        self.bm25_retriever = BM25Retriever(
            collection_name=collection_name,
            persist_dir=base_dir / "bm25",
        )

    def build_index(self, chunks: List[Chunk]) -> None:
        """Build both dense and BM25 indexes from the same chunks."""
        logger.info(
            f"Building hybrid index '{self.collection_name}' ({len(chunks)} chunks)..."
        )
        self.dense_retriever.build_index(chunks)
        self.bm25_retriever.build_index(chunks)
        logger.info(f"Hybrid index '{self.collection_name}' fully built.")

    def load_index(self) -> bool:
        """Load both indexes. Returns True only if both load successfully."""
        dense_ok = self.dense_retriever.load_index()
        bm25_ok = self.bm25_retriever.load_index()

        if dense_ok and bm25_ok:
            logger.info(f"Hybrid index '{self.collection_name}' loaded (dense + BM25).")
            return True

        if dense_ok and not bm25_ok:
            logger.warning("Dense index loaded but BM25 index missing. Hybrid retrieval degraded.")
            return True  # Can still function with dense only

        return False

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve using both retrievers and fuse with RRF."""
        if not query.strip():
            return []

        # Over-retrieve from each retriever (2x top_k) to give RRF more candidates
        over_retrieve_k = min(top_k * 3, 30)

        # Dense retrieval (semantic similarity)
        dense_results = self.dense_retriever.retrieve(
            query=query,
            top_k=over_retrieve_k,
            filter_metadata=filter_metadata,
        )

        # BM25 retrieval (keyword matching)
        bm25_results = self.bm25_retriever.retrieve(
            query=query,
            top_k=over_retrieve_k,
            filter_metadata=filter_metadata,
        )

        logger.debug(
            f"Hybrid retrieval: dense={len(dense_results)} results, "
            f"BM25={len(bm25_results)} results"
        )

        # Fuse with RRF
        if dense_results and bm25_results:
            fused = reciprocal_rank_fusion(
                [dense_results, bm25_results], k=self.rrf_k
            )
        elif dense_results:
            fused = dense_results
        elif bm25_results:
            fused = bm25_results
        else:
            fused = []

        # Return top_k fused results
        return fused[:top_k]
