"""Descriptive analysis (EDA tables) and risk-band analytics. No plotting here."""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def dataset_overview(df: pd.DataFrame, target: str) -> Dict[str, float]:
    """Headline facts about the loaded dataset."""
    return {"rows": int(len(df)), "columns": int(df.shape[1]),
            "default_rate": float(pd.to_numeric(df[target]).mean()),
            "defaults": int(pd.to_numeric(df[target]).sum()),
            "missing_cells_pct": float(df.isna().mean().mean()),
            "memory_mb": float(df.memory_usage(deep=True).sum() / 1e6)}


def missing_table(df: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """Columns with the highest share of missing values."""
    share = df.isna().mean().sort_values(ascending=False)
    return share[share > 0].head(top).rename("missing_share").reset_index().rename(columns={"index": "column"})


def numeric_columns(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Numeric columns that have more than 10 distinct values (useful for distributions)."""
    skip = set(exclude or [])
    return [c for c in df.select_dtypes(include=np.number).columns if c not in skip and df[c].nunique() > 10]


def categorical_columns(df: pd.DataFrame, max_levels: int = 30) -> List[str]:
    """Text columns with a manageable number of levels."""
    return [c for c in df.select_dtypes(exclude=np.number).columns if 1 < df[c].nunique() <= max_levels]


def default_rate_by_category(df: pd.DataFrame, col: str, target: str, min_count: int = 50) -> pd.DataFrame:
    """Default rate and volume per category level."""
    grouped = df.groupby(col, dropna=False)[target].agg(applications="size", default_rate="mean").reset_index()
    grouped[col] = grouped[col].astype(str)
    return grouped[grouped["applications"] >= min_count].sort_values("default_rate", ascending=False)


def default_rate_by_bins(values: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Default rate across quantile bins of a numeric variable."""
    frame = pd.DataFrame({"v": values.astype("float64").to_numpy(), "y": y.to_numpy()}).dropna()
    frame["bin"] = pd.qcut(frame["v"], bins, duplicates="drop")
    out = frame.groupby("bin", observed=True).agg(mean_value=("v", "mean"), default_rate=("y", "mean"),
                                                  n=("y", "size")).reset_index()
    out["bin"] = out["bin"].astype(str)
    return out


def assign_risk_grades(pd_scores: np.ndarray, labels=("A", "B", "C", "D", "E")) -> pd.Series:
    """Risk grade A (safest) to E from PD quintiles; used where the spec asks for 'loan grade'."""
    ranks = pd.Series(pd_scores).rank(method="first")
    return pd.qcut(ranks, len(labels), labels=list(labels)).astype(str)


def risk_band_matrix(dti: pd.Series, grades: pd.Series, y: np.ndarray, dti_bins=(0, .1, .2, .3, .42, 10)) -> pd.DataFrame:
    """Observed default rate by DTI band (rows) and risk grade (columns)."""
    frame = pd.DataFrame({"dti": dti.to_numpy(), "grade": grades.to_numpy(), "y": np.asarray(y)}).dropna(subset=["dti"])
    labels = []
    for lo, hi in zip(dti_bins[:-1], dti_bins[1:]):
        labels.append(f">{int(lo * 100)}%" if hi >= 10 else f"{int(lo * 100)}-{int(hi * 100)}%")
    frame["dti_band"] = pd.cut(frame["dti"], list(dti_bins), labels=labels, include_lowest=True)
    return frame.pivot_table(index="dti_band", columns="grade", values="y", aggfunc="mean", observed=False)


def correlation_with_target(df: pd.DataFrame, target: str, top: int = 15) -> pd.DataFrame:
    """Absolute Pearson correlation of numeric columns with the default flag."""
    numeric = df.select_dtypes(include=np.number)
    numeric = numeric.loc[:, numeric.nunique() > 1]
    corr = numeric.corrwith(pd.to_numeric(df[target])).drop(labels=[target], errors="ignore").dropna()
    out = corr.reindex(corr.abs().sort_values(ascending=False).index).head(top)
    return out.rename("correlation").reset_index().rename(columns={"index": "feature"})
