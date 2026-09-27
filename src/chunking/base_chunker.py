"""Base abstractions for document chunking in FinRAG-Eval Lab."""
from abc import ABC, abstractmethod
#Yeh Python mein ek blueprint ya contract banata hai. Agar aap chahte hain ki kisi base class ka direct object na bane, balki dusri child classes use inherit karein aur unmein ek specific function hona compulsory ho, tab ise use karte hain.


from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass # create constructor for below class automatically 
class Chunk:
    """Represents an atomic text chunk derived from a filing document."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    char_start: int = 0
    char_end: int = 0
    chunk_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk into dictionary format."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "chunk_index": self.chunk_index,
        }


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""

    @abstractmethod
    def chunk_document(self, document: Dict[str, Any]) -> List[Chunk]:
        """Split a processed filing document dictionary into a list of Chunks."""
        pass

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Chunk]:
        """Split multiple processed documents into a unified list of Chunks."""
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
