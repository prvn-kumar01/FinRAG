"""Multi-Query Rewriting & Expansion module for Phase 4.

Generates multiple alternative perspectives and financial terminologies for a user query,
retrieves candidates across all perspectives, and fuses them using Reciprocal Rank Fusion.
"""
import re
from typing import Any, Dict, List, Optional

from config.settings import GENERATION_MODEL, GROQ_API_KEY, MULTI_QUERY_COUNT, RRF_K
from src import logger
from src.retrieval.base_retriever import BaseRetriever, SearchResult
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion


MULTI_QUERY_SYSTEM = (
    "You are an AI financial research assistant. Your task is to generate {num_variants} "
    "different versions of the given financial user query to retrieve relevant documents "
    "from SEC 10-K and 10-Q filings.\n"
    "By generating multiple perspectives on the user question, your goal is to help "
    "overcome some of the limitations of distance-based similarity search.\n"
    "Rules:\n"
    "1. Formulate alternative versions using formal accounting / SEC terminology (e.g., 'net sales', 'consolidated results', 'Item 7 MD&A').\n"
    "2. If a specific product or company is mentioned, keep it in every query variation.\n"
    "3. Provide exactly {num_variants} alternative queries, one per line, without numbering or bullet points."
)


class MultiQueryRewriter:
    """Generates query variations and fuses multi-pass retrieval results."""

    def __init__(
        self,
        model: str = GENERATION_MODEL,
        num_variants: int = MULTI_QUERY_COUNT,
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.num_variants = num_variants
        self.api_key = GROQ_API_KEY if api_key is None else api_key

    def _fallback_expand(self, question: str) -> List[str]:
        """Heuristic financial query expansion when LLM is unavailable."""
        variants = [question]
        q_lower = question.lower()

        # Expansion 1: Revenue / Net Sales transformation
        if "revenue" in q_lower:
            variants.append(re.sub(r"\brevenue\b", "net sales", question, flags=re.IGNORECASE))
        elif "sales" in q_lower:
            variants.append(re.sub(r"\bsales\b", "total revenue", question, flags=re.IGNORECASE))

        # Expansion 2: Profit / Income transformation
        if "profit" in q_lower:
            variants.append(re.sub(r"\bprofit\b", "operating income", question, flags=re.IGNORECASE))
        elif "income" in q_lower:
            variants.append(re.sub(r"\bincome\b", "net earnings", question, flags=re.IGNORECASE))

        # Expansion 3: MD&A / SEC formal disclosure context
        variants.append(f"{question} Item 7 Management Discussion and Analysis")

        # Expansion 4: Consolidated Statements context
        variants.append(f"{question} Consolidated Financial Statements GAAP")

        # Deduplicate and return requested count
        unique_variants: List[str] = []
        for v in variants:
            clean_v = v.strip()
            if clean_v and clean_v not in unique_variants:
                unique_variants.append(clean_v)

        return unique_variants[: self.num_variants + 1]

    def rewrite_query(self, question: str) -> List[str]:
        """Generate alternative query formulations including the original question.

        Returns:
            List of query strings with the original query as the first item.
        """
        all_queries = [question.strip()]

        if not self.api_key:
            logger.debug("GROQ_API_KEY not set. Using heuristic query expander.")
            return self._fallback_expand(question)

        try:
            from groq import Groq

            client = Groq(api_key=self.api_key)
            system_prompt = MULTI_QUERY_SYSTEM.format(num_variants=self.num_variants)

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"User question: {question}"},
                ],
                temperature=0.3,
                max_tokens=300,
            )
            raw_output = response.choices[0].message.content.strip()

            lines = [line.strip().lstrip("0123456789.-* ") for line in raw_output.splitlines() if line.strip()]
            for line in lines:
                if line and line not in all_queries:
                    all_queries.append(line)

            logger.debug(f"Generated {len(all_queries)} query variants (including original).")
            return all_queries[: self.num_variants + 1]

        except Exception as e:
            logger.warning(f"Multi-query expansion via Groq failed ({e}). Falling back to heuristics.")
            return self._fallback_expand(question)

    def retrieve_and_fuse(
        self,
        retriever: BaseRetriever,
        question: str,
        top_k: int = 15,
        rrf_k: int = RRF_K,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Execute multi-query retrieval and merge candidate lists via RRF.

        Args:
            retriever: Any BaseRetriever instance (Dense, BM25, or Hybrid).
            question: Original user query.
            top_k: Number of candidates to retrieve per variant.
            rrf_k: RRF smoothing constant.
            filter_metadata: Optional metadata filter dict.

        Returns:
            Fused and deduplicated List[SearchResult].
        """
        variants = self.rewrite_query(question)
        candidate_lists: List[List[SearchResult]] = []

        for query_variant in variants:
            results = retriever.retrieve(
                query=query_variant,
                top_k=top_k,
                filter_metadata=filter_metadata,
            )
            if results:
                candidate_lists.append(results)

        if not candidate_lists:
            return []

        # If only one list had results, return it
        if len(candidate_lists) == 1:
            return candidate_lists[0]

        # Fuse all candidate lists via Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(candidate_lists, k=rrf_k)
        return fused
