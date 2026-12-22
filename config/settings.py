"""Centralized configuration for FinRAG-Eval Lab.

Loads settings from environment variables (.env) with sensible production defaults.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Directory Layout
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_GOLDEN_DIR = DATA_DIR / "golden"
VECTORSTORES_DIR = BASE_DIR / "vectorstores"
RESULTS_DIR = BASE_DIR / "results"
CONFIG_DIR = BASE_DIR / "config"
PROMPTS_DIR = CONFIG_DIR / "prompts"
LOGS_DIR = BASE_DIR / "logs"

# Ensure critical runtime directories exist
for directory in [
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_GOLDEN_DIR,
    VECTORSTORES_DIR,
    RESULTS_DIR,
    PROMPTS_DIR,
    LOGS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Target Companies
TARGET_COMPANIES = {
    "AAPL": {
        "name": "Apple Inc.",
        "cik": "0000320193",
        "description": "Consumer electronics, software, and online services.",
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "cik": "0000789019",
        "description": "Software, cloud computing, personal computers, and services.",
    },
    "TSLA": {
        "name": "Tesla, Inc.",
        "cik": "0001318605",
        "description": "Electric vehicles, energy storage, and clean energy.",
    },
}

# SEC EDGAR Settings
SEC_EDGAR_COMPANY_NAME = os.getenv("SEC_EDGAR_COMPANY_NAME", "FinRAGLab")
SEC_EDGAR_EMAIL = os.getenv("SEC_EDGAR_EMAIL", "researcher@finraglab.internal")

# API Keys & Observability
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")

# LangSmith Observability Settings
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true").lower() == "true"
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "finrag-eval-lab")
LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

if LANGCHAIN_TRACING_V2 and LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = LANGCHAIN_ENDPOINT

# Model Configurations
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen/qwen3.8-27b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Chunking Configuration
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Semantic Chunking Configuration (Phase 3)
SEMANTIC_BREAKPOINT_PERCENTILE = 30
MIN_SEMANTIC_CHUNK_SIZE = 200
MAX_SEMANTIC_CHUNK_SIZE = 3000
TABLE_CONTEXT_PREFIX_SENTENCES = 3

# Retrieval Configuration
DEFAULT_TOP_K = 10
RRF_K = 60

# Phase 4: Query Enhancement & Reranking Configuration
RETRIEVAL_POOL_SIZE = int(os.getenv("RETRIEVAL_POOL_SIZE", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", "16"))
MULTI_QUERY_COUNT = int(os.getenv("MULTI_QUERY_COUNT", "3"))
HYDE_MAX_TOKENS = int(os.getenv("HYDE_MAX_TOKENS", "256"))

# Phase 5: Agentic RAG Configuration (CRAG / Self-RAG / Multi-Hop)
AGENT_MAX_RETRIES = int(os.getenv("AGENT_MAX_RETRIES", "2"))
AGENT_MIN_RELEVANT_DOCS = int(os.getenv("AGENT_MIN_RELEVANT_DOCS", "1"))
AGENT_DOC_RELEVANCE_RATIO = float(os.getenv("AGENT_DOC_RELEVANCE_RATIO", "0.40"))
AGENT_TOP_K_PER_HOP = int(os.getenv("AGENT_TOP_K_PER_HOP", "5"))
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "3"))
ENABLE_WEB_SEARCH_FALLBACK = os.getenv("ENABLE_WEB_SEARCH_FALLBACK", "true").lower() == "true"

# Phase 6: Multi-Tenant Safety & Guardrails Configuration
ALLOWED_COMPANIES = list(TARGET_COMPANIES.keys())
SCOPE_ADHERENCE_THRESHOLD = 0.90     # GUARDRAIL
PII_DETECTION_THRESHOLD = 1.00       # Zero-tolerance GATE
TOXICITY_THRESHOLD = 0.00            # Zero-tolerance GATE
ENABLE_PII_REDACTION = os.getenv("ENABLE_PII_REDACTION", "true").lower() == "true"
ENABLE_SCOPE_GUARD = os.getenv("ENABLE_SCOPE_GUARD", "true").lower() == "true"
ENABLE_TOXICITY_GUARD = os.getenv("ENABLE_TOXICITY_GUARD", "true").lower() == "true"
PRESIDIO_SPACY_MODEL = os.getenv("PRESIDIO_SPACY_MODEL", "en_core_web_sm")

# Evaluation Metric Thresholds (DeepEval)
FAITHFULNESS_THRESHOLD = 0.70
ANSWER_RELEVANCY_THRESHOLD = 0.70
CONTEXTUAL_PRECISION_THRESHOLD = 0.60
CONTEXTUAL_RECALL_THRESHOLD = 0.60
CONTEXTUAL_RELEVANCY_THRESHOLD = 0.50
COMPANY_ISOLATION_THRESHOLD = 1.00  # Zero-tolerance GATE

# Runtime Environment
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

