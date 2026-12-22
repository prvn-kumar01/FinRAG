"""Generation module for FinRAG-Eval Lab.

Loads structured YAML prompts and synthesizes answers using Groq-hosted Llama-3 models
with citation of filing sources, numeric fidelity, and an offline mock mode.
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml

from config.settings import GENERATION_MODEL, GROQ_API_KEY, PROMPTS_DIR
from src import logger
from src.retrieval.base_retriever import SearchResult


class RAGGenerator:
    """Manages prompt rendering and LLM generation over retrieved filing contexts."""

    def __init__(
        self,
        prompt_version: str = "v1_baseline",
        model: str = GENERATION_MODEL,
        temperature: float = 0.1,
        api_key: Optional[str] = None,
    ):
        self.prompt_version = prompt_version
        self.model = model
        self.temperature = temperature
        self.api_key = api_key or GROQ_API_KEY
        self.prompts_dir = PROMPTS_DIR
        self.prompt_config = self._load_prompt_template(prompt_version)

    def _load_prompt_template(self, version: str) -> Dict[str, str]:
        """Load YAML prompt configuration by version name."""
        prompt_file = self.prompts_dir / f"{version}.yaml"
        if not prompt_file.exists():
            raise FileNotFoundError(f"Prompt template not found at {prompt_file}")

        with open(prompt_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data

    def format_context(self, chunks: List[Union[SearchResult, Dict[str, Any], str]]) -> str:
        """Format retrieved search results or chunk texts into a readable context block."""
        if not chunks:
            return "No relevant filing excerpts found."

        formatted_parts: List[str] = []
        for i, item in enumerate(chunks, 1):
            if isinstance(item, SearchResult):
                meta = item.metadata
                header = f"--- [Excerpt {i}] (Company: {meta.get('company', 'Unknown')}, Period: {meta.get('filing_period', 'Unknown')}, Section: {meta.get('section_title', 'General')}) ---"
                formatted_parts.append(f"{header}\n{item.text.strip()}")
            elif isinstance(item, dict):
                meta = item.get("metadata", {})
                header = f"--- [Excerpt {i}] (Company: {meta.get('company', 'Unknown')}, Period: {meta.get('filing_period', 'Unknown')}, Section: {meta.get('section_title', 'General')}) ---"
                text = item.get("text", str(item))
                formatted_parts.append(f"{header}\n{text.strip()}")
            elif isinstance(item, str):
                formatted_parts.append(f"--- [Excerpt {i}] ---\n{item.strip()}")

        return "\n\n".join(formatted_parts)

    def _mock_generate(self, question: str, context_text: str) -> str:
        """Deterministic offline fallback when GROQ_API_KEY is not configured."""
        if not context_text or context_text == "No relevant filing excerpts found.":
            return "I cannot find this information in the provided filings."

        # Extract sentences from context that share keywords with the question
        keywords = set(re.findall(r"\w{4,}", question.lower())) - {
            "what", "when", "where", "which", "whose", "total", "were", "does", "have"
        }
        lines = [line.strip() for line in context_text.splitlines() if line.strip() and not line.startswith("---")]

        best_matches: List[str] = []
        for line in lines:
            line_words = set(re.findall(r"\w{4,}", line.lower()))
            overlap = keywords.intersection(line_words)
            if overlap:
                best_matches.append(line)

        if best_matches:
            # Return top 2 matching excerpts as the grounded factual answer
            return " ".join(best_matches[:2])

        # Return first substantive sentence
        first_content = next((line for line in lines if len(line) > 30), "")
        return first_content or "I cannot find this information in the provided filings."

    def generate(
        self,
        question: str,
        retrieved_context: List[Union[SearchResult, Dict[str, Any], str]],
        feedback: str = "",
    ) -> Dict[str, Any]:
        """Generate an answer to question given retrieved context."""
        context_str = self.format_context(retrieved_context)

        system_prompt = self.prompt_config.get("system", "").strip()
        human_template = self.prompt_config.get("human", "").strip()
        format_kwargs: Dict[str, str] = {"context": context_str, "question": question}
        if "{feedback_section}" in human_template:
            format_kwargs["feedback_section"] = (
                f"\nCorrective Feedback (address this carefully):\n{feedback.strip()}\n"
                if feedback and feedback.strip()
                else ""
            )
        user_message = human_template.format(**format_kwargs)

        # Call Groq if API key exists
        if self.api_key:
            try:
                from groq import Groq
                client = Groq(api_key=self.api_key)

                logger.debug(f"Generating answer using {self.model} on Groq...")
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    temperature=self.temperature,
                )
                answer = response.choices[0].message.content.strip()
                return {
                    "answer": answer,
                    "context_used": context_str,
                    "model": self.model,
                    "prompt_version": self.prompt_version,
                    "is_mock": False,
                }
            except Exception as e:
                logger.error(f"Groq generation failed ({e}). Falling back to offline mode.")

        # Offline fallback
        answer = self._mock_generate(question, context_str)
        return {
            "answer": answer,
            "context_used": context_str,
            "model": "offline-fallback",
            "prompt_version": self.prompt_version,
            "is_mock": True,
        }
