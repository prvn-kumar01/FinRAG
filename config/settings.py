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

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")

# Model Configurations
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

# Chunking Configuration
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# Retrieval Configuration
DEFAULT_TOP_K = 10
RRF_K = 60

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
