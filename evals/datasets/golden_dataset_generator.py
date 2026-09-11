"""Golden QA Dataset Generator for FinRAG-Eval Lab.

Supports:
1. LLM-assisted seed question generation using Groq / Llama-3 from processed filings
2. Template-based extraction fallback
3. Human-in-the-loop review and validation against GoldenQAPair schema
4. Dataset persistence to data/golden/
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import (
    DATA_GOLDEN_DIR,
    DATA_PROCESSED_DIR,
    GENERATION_MODEL,
    GROQ_API_KEY,
)
from evals.datasets.dataset_validator import GoldenDataset, GoldenQAPair, validate_dataset_file
from src import logger

SEED_GENERATION_PROMPT = """You are a senior financial analyst creating evaluation questions for a production RAG system
that answers user queries regarding SEC 10-K filings.

Given the following filing excerpt from {company} ({filing_period}), generate {n} diverse question-answer pairs.

Rules:
1. Questions must sound natural — exactly how an equity research analyst, portfolio manager, or auditor would ask.
2. Include a mix of:
   - Factual lookup (single-hop): "What was Apple's total revenue in FY2024?"
   - Comparative: "How did automotive gross margin change between 2023 and 2024?"
   - Risk / qualitative: "What supply chain vulnerabilities does the company cite?"
   - Numeric precision: "What was the exact operating income in millions?"
3. Expected answers must be accurate and verbatim or directly derived from the excerpt.
4. Include the exact source_passage excerpt that supports the answer.

Filing excerpt:
\"\"\"
{excerpt}
\"\"\"

Output format: Return ONLY a valid JSON array of objects with the following keys:
[
  {{
    "id": "seed_001",
    "question": "...",
    "expected_answer": "...",
    "source_passage": "...",
    "category": "factual" | "comparative" | "risk" | "numeric" | "multi-hop",
    "difficulty": "easy" | "medium" | "hard",
    "requires_table": true | false,
    "requires_multi_doc": false
  }}
]
"""


class GoldenDatasetGenerator:
    """Generates and manages golden QA evaluation pairs."""

    def __init__(self, output_dir: Path = DATA_GOLDEN_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = GROQ_API_KEY

    def generate_seeds_with_llm(
        self,
        excerpt: str,
        company: str,
        filing_period: str,
        num_pairs: int = 3,
    ) -> List[Dict[str, Any]]:
        """Generate candidate QA pairs using Groq LLM."""
        if not self.api_key:
            logger.warning("GROQ_API_KEY not set. Skipping LLM seed generation.")
            return []

        try:
            from groq import Groq
            client = Groq(api_key=self.api_key)

            prompt = SEED_GENERATION_PROMPT.format(
                company=company,
                filing_period=filing_period,
                n=num_pairs,
                excerpt=excerpt[:4000],
            )

            response = client.chat.completions.create(
                model=GENERATION_MODEL,
                messages=[
                    {"role": "system", "content": "You are a financial analyst evaluation data generator. Output only JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )

            raw_text = response.choices[0].message.content
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "questions" in parsed:
                pairs = parsed["questions"]
            elif isinstance(parsed, list):
                pairs = parsed
            else:
                pairs = list(parsed.values())[0] if parsed else []

            # Populate metadata
            for p in pairs:
                p["company"] = company
                p["filing_period"] = filing_period
                p["filing_type"] = "10-K"
                p["version"] = "v1"
                p["confidence"] = "needs-review"

            return pairs
        except Exception as e:
            logger.error(f"Failed to generate LLM seeds: {e}")
            return []

    def save_dataset(
        self,
        qa_pairs: List[Dict[str, Any]],
        filename: str = "v1_baseline_golden.json",
        version: str = "v1",
        description: str = "FinRAG-Eval Lab v1 Baseline Golden Dataset",
    ) -> Path:
        """Validate and write golden dataset to JSON."""
        # Convert each dict into GoldenQAPair to enforce schema
        validated_pairs = []
        for i, pair in enumerate(qa_pairs):
            if "id" not in pair:
                pair["id"] = f"golden_{i+1:03d}"
            if "version" not in pair:
                pair["version"] = version
            validated = GoldenQAPair(**pair)
            validated_pairs.append(validated.model_dump())

        dataset = {
            "version": version,
            "description": description,
            "created_at": datetime.utcnow().isoformat(),
            "qa_pairs": validated_pairs,
        }

        out_path = self.output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(validated_pairs)} golden QA pairs to {out_path}")
        validate_dataset_file(out_path)
        return out_path
