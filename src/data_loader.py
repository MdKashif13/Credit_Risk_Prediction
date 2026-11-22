"""Loading, merging and validating input data (CSV files or uploads)."""
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

import config
from src.utils import get_logger

log = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when an input dataset cannot be used for modelling."""


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory use: float64 -> float32, int64 -> smallest int."""
    for col in df.select_dtypes(include="float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include="int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def find_csv_parts(folder: Path = config.RAW_DIR, pattern: str = config.RAW_FILE_PATTERN) -> List[Path]:
    """List CSV files in a folder, sorted so that part_1 comes before part_2."""
    return sorted(Path(folder).glob(pattern))


def load_csv_parts(sources: Sequence) -> pd.DataFrame:
    """Read several CSV files (paths or file-like objects) and stack them as one table.

    A single logical dataset is often split into parts; every part must share
    the same columns. Fully duplicated rows created by overlapping parts are removed.
    """
    if not sources:
        raise DataValidationError("No CSV files were provided.")
    frames = []
    for src in sources:
        try:
            frames.append(_downcast(pd.read_csv(src, low_memory=False)))
        except Exception as exc:  # unreadable / not a CSV
            name = getattr(src, "name", str(src))
            raise DataValidationError(f"Could not read '{name}': {exc}") from exc
    base_cols = list(frames[0].columns)
    for i, frame in enumerate(frames[1:], start=2):
        if set(frame.columns) != set(base_cols):
            raise DataValidationError(f"File #{i} has different columns from file #1; "
                                      "parts of one dataset must share the same header.")
    df = pd.concat([f[base_cols] for f in frames], ignore_index=True)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) < before:
        log.info("Removed %d fully duplicated rows", before - len(df))
    log.info("Loaded %d rows x %d columns from %d file(s)", df.shape[0], df.shape[1], len(frames))
    return df


def is_binary(series: pd.Series) -> bool:
    """True when a column holds exactly the values {0, 1} (ignoring NaN)."""
    values = pd.unique(series.dropna())
    if len(values) != 2:
        return False
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    return set(numeric.tolist()) == {0, 1}


def detect_target_column(df: pd.DataFrame) -> Optional[str]:
    """Guess the binary default flag: known names first, then None."""
    for name in config.DEFAULT_TARGET_CANDIDATES:
        if name in df.columns and is_binary(df[name]):
            return name
    return None


def detect_id_column(df: pd.DataFrame) -> Optional[str]:
    """Guess the row identifier column."""
    for name in config.ID_COLUMN_CANDIDATES:
        if name in df.columns:
            return name
    return None


def validate_dataset(df: pd.DataFrame, target: str) -> None:
    """Raise a clear error if the data cannot support a default model."""
    if target not in df.columns:
        raise DataValidationError(f"Target column '{target}' not found.")
    if not is_binary(df[target]):
        raise DataValidationError(f"Target '{target}' must be binary (0/1).")
    if len(df) < 500:
        raise DataValidationError("At least 500 rows are needed to train a reliable model.")
    positives = int(pd.to_numeric(df[target]).sum())
    if positives < 50 or len(df) - positives < 50:
        raise DataValidationError("Each class needs at least 50 examples.")


def load_default_data() -> Optional[pd.DataFrame]:
    """Load data/raw parts if present, otherwise the bundled sample, otherwise None."""
    for folder in (config.RAW_DIR, config.SAMPLE_DIR):
        parts = find_csv_parts(folder)
        if parts:
            return load_csv_parts(parts)
    return None
