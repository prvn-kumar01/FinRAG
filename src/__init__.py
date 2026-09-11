"""FinRAG-Eval Lab source package with Loguru logging configuration."""
import sys
from loguru import logger
from config.settings import LOGS_DIR, LOG_LEVEL

# Remove default loguru handler
logger.remove()

# Add colored console handler
logger.add(
    sys.stdout,
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level=LOG_LEVEL,
)

# Add rotating file handler
logger.add(
    LOGS_DIR / "finrag.log",
    rotation="10 MB",
    retention="30 days",
    compression="zip",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    level="DEBUG",
    encoding="utf-8",
)

__all__ = ["logger"]
