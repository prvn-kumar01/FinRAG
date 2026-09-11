"""Base abstractions for retrieval models in FinRAG-Eval Lab."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.chunking.base_chunker import Chunk


@dataclass
class SearchResult:
    """Represents a scored retrieved chunk."""

    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert SearchResult into dictionary format."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
            "rank": self.rank,
        }


class BaseRetriever(ABC):
    """Abstract base class for all retrieval strategies (dense, BM25, hybrid)."""

    @abstractmethod
    def build_index(self, chunks: List[Chunk]) -> None:
        """Construct and persist the search index from chunks."""
        pass

    @abstractmethod
    def load_index(self) -> bool:
        """Load an existing persisted index from disk. Returns True if successful."""
        pass

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve top_k matching chunks for query, applying optional metadata filters."""
        pass
