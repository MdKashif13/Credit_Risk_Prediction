"""Small shared helpers: logging, formatting, hashing, directories."""
import hashlib
import logging
from pathlib import Path

import pandas as pd


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a consistent format."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    return logging.getLogger(name)


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def pct(value: float, digits: int = 2) -> str:
    """Format a fraction as a percentage string."""
    return f"{value * 100:.{digits}f}%"


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Cheap, stable hash of a dataframe, used as a cache key."""
    sample = df.head(200).to_csv(index=False).encode()
    meta = f"{df.shape}|{list(df.columns)}".encode()
    return hashlib.md5(sample + meta).hexdigest()
