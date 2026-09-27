"""HyDE (Hypothetical Document Embeddings) Query Transformer.

Synthesizes a hypothetical SEC 10-K/10-Q excerpt that directly answers the user's
question, shifting the query vector from colloquial user space into formal
financial disclosure embedding space.
"""
from typing import Optional

from config.settings import GENERATION_MODEL, GROQ_API_KEY, HYDE_MAX_TOKENS
from src import logger


HYDE_PROMPT_SYSTEM = (
    "You are an expert financial analyst and SEC reporting specialist. "
    "Given a financial question, write a concise, formal hypothetical excerpt "
    "from an SEC 10-K or 10-Q filing that directly answers the question. "
    "Use standard financial reporting conventions, GAAP terminology, and official filing tone. "
    "Do NOT include commentary, preamble, or markdown headers—output ONLY the filing passage."
)

HYDE_PROMPT_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Hypothetical SEC Filing Excerpt:"
)


class HyDEQueryTransformer:
    """Transforms a user question into a hypothetical SEC disclosure passage."""

    def __init__(
        self,
        model: str = GENERATION_MODEL,
        temperature: float = 0.2,
        max_tokens: int = HYDE_MAX_TOKENS,
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = GROQ_API_KEY if api_key is None else api_key

    def _fallback_generate(self, question: str) -> str:
        """Deterministic offline fallback to construct a formal financial passage."""
        q_clean = question.strip().rstrip("?")
        return (
            f"Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations. "
            f"With respect to {q_clean}, the Company reports consolidated operational metrics, revenues, "
            f"and expenses in accordance with GAAP. Significant factors impacting these results included "
            f"volume shifts, market demand, and foreign currency fluctuations during the fiscal period."
        )

    def generate_hypothetical_document(self, question: str) -> str:
        """Generate a hypothetical financial filing document for the question."""
        if not self.api_key:
            logger.debug("GROQ_API_KEY not set. Using offline template for HyDE.")
            return self._fallback_generate(question)

        try:
            from groq import Groq

            client = Groq(api_key=self.api_key)
            prompt = HYDE_PROMPT_USER_TEMPLATE.format(question=question)

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": HYDE_PROMPT_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            hypothetical = response.choices[0].message.content.strip()
            if hypothetical:
                return hypothetical
        except Exception as e:
            logger.warning(f"HyDE generation via Groq failed ({e}). Using fallback.")

        return self._fallback_generate(question)

    def transform(self, question: str) -> str:
        """Transform user question into a hypothetical document for retrieval."""
        return self.generate_hypothetical_document(question)
