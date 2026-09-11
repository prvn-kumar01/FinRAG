"""Schema validation for FinRAG-Eval Lab Golden Datasets.

Ensures that every golden question-answer pair conforms to the required fields,
valid categories, companies, and difficulty ratings.
"""
import json
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError

from src import logger


class GoldenQAPair(BaseModel):
    """Schema for a single golden evaluation question-answer pair."""

    id: str = Field(..., description="Unique identifier, e.g. golden_001")
    version: str = Field("v1", description="Dataset version tag, e.g. v1, v2")
    question: str = Field(..., min_length=10, description="Evaluation question")
    expected_answer: str = Field(..., min_length=10, description="Ground truth answer")
    source_passage: str = Field(..., min_length=20, description="Exact source context supporting answer")
    category: Literal["factual", "comparative", "risk", "numeric", "multi-hop"] = Field(
        ..., description="Question taxonomy category"
    )
    difficulty: Literal["easy", "medium", "hard"] = Field(
        ..., description="Difficulty rating"
    )
    company: str = Field(..., description="Company ticker, e.g. AAPL, MSFT, TSLA")
    filing_type: Literal["10-K", "10-Q"] = Field("10-K", description="SEC filing form")
    filing_period: str = Field(..., description="Fiscal period, e.g. FY2024")
    requires_table: bool = Field(False, description="Whether answer requires tabular data")
    requires_multi_doc: bool = Field(False, description="Whether answer requires multi-document reasoning")
    confidence: Literal["verified", "needs-review", "rejected"] = Field(
        "verified", description="Human verification status"
    )


class GoldenDataset(BaseModel):
    """Schema for a complete golden dataset version."""

    version: str
    description: str
    created_at: str
    qa_pairs: List[GoldenQAPair]


def validate_dataset_file(file_path: Path) -> bool:
    """Validate a JSON file containing a golden dataset against the schema."""
    file_path = Path(file_path)
    if not file_path.exists():
        logger.error(f"Dataset file not found: {file_path}")
        return False

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            items = [GoldenQAPair(**item) for item in data]
            logger.info(f"Successfully validated {len(items)} QA pairs in {file_path.name}")
            return True
        elif isinstance(data, dict) and "qa_pairs" in data:
            ds = GoldenDataset(**data)
            logger.info(f"Successfully validated dataset '{ds.version}' with {len(ds.qa_pairs)} QA pairs.")
            return True
        else:
            logger.error(f"Unrecognized dataset format in {file_path.name}")
            return False

    except ValidationError as e:
        logger.error(f"Validation error in {file_path.name}:\n{e}")
        return False
    except Exception as e:
        logger.error(f"Failed to read dataset file {file_path.name}: {e}")
        return False
