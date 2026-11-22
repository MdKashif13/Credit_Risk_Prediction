"""Fair-lending audit: Adverse Impact Ratio (AIR) across demographic slices."""
from typing import Dict, List

import numpy as np
import pandas as pd

import config


def build_group_labels(series: pd.Series, name: str = "") -> pd.Series:
    """Turn a column into audit groups. Day-count age columns become age bands."""
    if name.upper() == "DAYS_BIRTH" or name.upper().endswith("DAYS_BIRTH"):
        years = -series.astype("float64") / 365.25
        return pd.cut(years, [0, 30, 40, 50, 60, 200], labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(object)
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 8:
        return pd.qcut(series, 4, duplicates="drop").astype(str)
    return series.astype(object).where(series.notna(), "Unknown")


def adverse_impact_table(groups: pd.Series, approved: np.ndarray, actual_default: np.ndarray = None,
                         min_size: int = config.MIN_GROUP_SIZE) -> pd.DataFrame:
    """Approval rate per group and AIR relative to the group with the highest approval rate.

    AIR = group approval rate / reference approval rate. Values below 0.80
    (the four-fifths rule) are flagged for fair-lending review. Groups smaller
    than `min_size` are shown but not used as reference or flagged.
    """
    frame = pd.DataFrame({"group": groups.to_numpy(), "approved": np.asarray(approved).astype(int)})
    if actual_default is not None:
        frame["default"] = np.asarray(actual_default)
    agg = frame.groupby("group").agg(n=("approved", "size"), approval_rate=("approved", "mean"))
    if actual_default is not None:
        agg["observed_default_rate"] = frame.groupby("group")["default"].mean()
    eligible = agg[agg["n"] >= min_size]
    if eligible.empty:
        agg["air"], agg["flag"] = np.nan, "n/a (small groups)"
        return agg.reset_index()
    reference = eligible["approval_rate"].max()
    agg["air"] = agg["approval_rate"] / reference if reference > 0 else np.nan
    agg["flag"] = np.where(agg["n"] < min_size, "small group",
                           np.where(agg["air"] >= config.AIR_THRESHOLD, "PASS", "REVIEW"))
    return agg.reset_index().sort_values("air", ascending=False)


def run_fairness_audit(raw_df: pd.DataFrame, approved: np.ndarray, audit_columns: List[str],
                       actual_default: np.ndarray = None) -> Dict[str, pd.DataFrame]:
    """AIR table for every audit column that exists in the data."""
    results = {}
    for col in audit_columns:
        if col in raw_df.columns:
            groups = build_group_labels(raw_df[col].reset_index(drop=True), col)
            results[col] = adverse_impact_table(groups, approved, actual_default)
    return results


def default_audit_columns(columns: List[str]) -> List[str]:
    """Preferred audit slices that exist in the data, else any protected-looking column."""
    from src.feature_engineering import is_protected
    preferred = [c for c in config.AUDIT_PREFERRED if c in columns]
    return preferred or [c for c in columns if is_protected(c)]
