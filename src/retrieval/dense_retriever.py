"""Dense vector retriever using ChromaDB and SentenceTransformers.

Builds and queries persistent vector indexes using local embedding models
(default: all-MiniLM-L6-v2) with cosine similarity and metadata filtering.
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import EMBEDDING_MODEL, VECTORSTORES_DIR
from src import logger
from src.chunking.base_chunker import Chunk
from src.retrieval.base_retriever import BaseRetriever, SearchResult


class DenseRetriever(BaseRetriever):
    """ChromaDB-backed dense vector retriever with SentenceTransformer embeddings."""

    def __init__(
        self,
        collection_name: str = "v1_naive",
        model_name: str = EMBEDDING_MODEL,
        persist_dir: Optional[Path] = None,
    ):
        self.collection_name = collection_name
        self.model_name = model_name
        self.persist_dir = Path(persist_dir or (VECTORSTORES_DIR / collection_name))
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._client = None
        self._collection = None

    @property
    def model(self):
        """Lazy load SentenceTransformer model on first usage."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def client(self):
        """Lazy load PersistentClient."""
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    @property
    def collection(self):
        """Get or initialize the Chroma collection."""
        if self._collection is None:
            # Cosine distance collection
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", "model": self.model_name},
            )
        return self._collection

    def close(self) -> None:
        """Release Chroma client handles and references."""
        self._collection = None
        self._client = None

    def build_index(self, chunks: List[Chunk], batch_size: int = 256) -> None:
        """Embed chunks and persist into ChromaDB."""
        if not chunks:
            logger.warning("No chunks provided to build_index.")
            return

        logger.info(
            f"Building dense vector index '{self.collection_name}' for {len(chunks)} chunks..."
        )

        texts = [chunk.text for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        # Sanitize metadata for Chroma (Chroma accepts str, int, float, bool)
        metadatas = []
        for c in chunks:
            clean_meta = {}
            for k, v in c.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                else:
                    clean_meta[k] = str(v)
            metadatas.append(clean_meta)

        # Compute embeddings in batches
        all_embeddings = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Upsert into Chroma in batches
        for i in range(0, len(chunks), batch_size):
            batch_end = min(i + batch_size, len(chunks))
            self.collection.upsert(
                ids=ids[i:batch_end],
                embeddings=all_embeddings[i:batch_end].tolist(),
                documents=texts[i:batch_end],
                metadatas=metadatas[i:batch_end],
            )

        logger.info(
            f"Index '{self.collection_name}' successfully built and persisted at {self.persist_dir} (total items: {self.collection.count()})."
        )

    def load_index(self) -> bool:
        """Check if index exists and has stored documents."""
        try:
            count = self.collection.count()
            if count > 0:
                logger.info(f"Loaded index '{self.collection_name}' with {count} items.")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to load index '{self.collection_name}': {e}")
            return False

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve top_k matching chunks for query."""
        if not query.strip():
            return []

        # Encode query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].tolist()

        # Build where clause if filter_metadata provided
        where_clause = None
        if filter_metadata:
            # If multiple keys, Chroma requires '$and': [...]
            if len(filter_metadata) == 1:
                where_clause = filter_metadata
            else:
                where_clause = {"$and": [{k: v} for k, v in filter_metadata.items()]}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
        )

        search_results: List[SearchResult] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return search_results

        ids = results["ids"][0]
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        distances = results["distances"][0] if results["distances"] else []

        for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, distances), 1):
            # Chroma cosine distance = 1 - cosine_similarity.
            # Normalize score to [0, 1] range: score = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - dist))
            search_results.append(
                SearchResult(
                    chunk_id=cid,
                    text=doc,
                    score=similarity,
                    metadata=meta or {},
                    rank=rank,
                )
            )

        return search_results
