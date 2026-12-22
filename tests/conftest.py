"""Pytest defaults for reliable offline test execution."""
import os

# Avoid slow HuggingFace Hub HEAD retries and LangSmith uploads during unit tests.
# Override explicitly in shell if online model downloads or tracing are desired.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
