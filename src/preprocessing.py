"""Splitting and Weight-of-Evidence (WoE) preprocessing for the scorecard model."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src.utils import get_logger

log = get_logger(__name__)
MISSING_LABEL = "MISSING"


# ------------------------------------------------------------------ splitting
def split_data(df: pd.DataFrame, target: str, time_col: Optional[str] = None,
               random_state: int = config.RANDOM_STATE) -> Dict[str, pd.DataFrame]:
    """Return train / valid / test frames.

    With a time column the split is out-of-time (oldest 60% train, next 20%
    validation, newest 20% test) as the spec requires. Without one, a
    stratified random split is used because no vintage information exists.
    """
    if time_col and time_col in df.columns:
        ordered = df.sort_values(time_col).reset_index(drop=True)
        n = len(ordered)
        i_valid = int(n * (1 - config.TEST_SIZE - config.VALID_SIZE))
        i_test = int(n * (1 - config.TEST_SIZE))
        parts = {"train": ordered.iloc[:i_valid], "valid": ordered.iloc[i_valid:i_test],
                 "test": ordered.iloc[i_test:]}
        mode = f"out-of-time on '{time_col}'"
    else:
        rest, test = train_test_split(df, test_size=config.TEST_SIZE, stratify=df[target],
                                      random_state=random_state)
        valid_share = config.VALID_SIZE / (1 - config.TEST_SIZE)
        train, valid = train_test_split(rest, test_size=valid_share, stratify=rest[target],
                                        random_state=random_state)
        parts = {"train": train, "valid": valid, "test": test}
        mode = "stratified random (no time column)"
    log.info("Split (%s): %s", mode, {k: len(v) for k, v in parts.items()})
    parts = {k: v.reset_index(drop=True) for k, v in parts.items()}
    parts["mode"] = mode  # type: ignore[assignment]
    return parts


def stratified_sample(df: pd.DataFrame, target: str, max_rows: int,
                      random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Down-sample while preserving the default rate (used to keep the app responsive)."""
    if max_rows is None or len(df) <= max_rows:
        return df
    sampled, _ = train_test_split(df, train_size=max_rows, stratify=df[target], random_state=random_state)
    return sampled.reset_index(drop=True)


# ------------------------------------------------------------------ WoE
class WoEEncoder:
    """Weight-of-Evidence binning for numeric and categorical predictors.

    WoE = ln(share of non-defaults / share of defaults) per bin. Missing values
    get their own bin, so no imputation is required. The fitted bin tables are
    kept for reporting and for generating adverse-action reason codes.
    """

    def __init__(self, max_bins: int = config.MAX_BINS, min_bin_share: float = config.MIN_BIN_SHARE,
                 rare_share: float = config.RARE_CATEGORY_SHARE, smoothing: float = 0.5):
        self.max_bins, self.min_bin_share = max_bins, min_bin_share
        self.rare_share, self.smoothing = rare_share, smoothing
        self.bin_edges_: Dict[str, np.ndarray] = {}
        self.categories_: Dict[str, List] = {}
        self.woe_maps_: Dict[str, Dict] = {}
        self.tables_: Dict[str, pd.DataFrame] = {}
        self.iv_: Dict[str, float] = {}

    # ---- fitting
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEEncoder":
        y = y.reset_index(drop=True).astype(int)
        X = X.reset_index(drop=True)
        for col in X.columns:
            labels = self._fit_binning(col, X[col], y)
            self._fit_woe(col, labels, y)
        return self

    def _fit_binning(self, col: str, series: pd.Series, y: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series):
            values = series.astype("float64")
            n_bins = max(2, min(self.max_bins, int(1 / self.min_bin_share)))
            edges = np.unique(np.nanquantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
            self.bin_edges_[col] = edges
        else:
            shares = series.value_counts(normalize=True)
            self.categories_[col] = shares[shares >= self.rare_share].index.tolist()
        return self._apply_binning(col, series)

    def _apply_binning(self, col: str, series: pd.Series) -> pd.Series:
        if col in self.bin_edges_:
            values = series.astype("float64").to_numpy()
            idx = np.searchsorted(self.bin_edges_[col], values, side="right")
            labels = pd.Series(idx.astype(object), index=series.index)
            labels[np.isnan(values)] = MISSING_LABEL
            return labels
        cats = set(self.categories_[col])
        labels = series.where(series.isin(cats), "OTHER").astype(object)
        labels[series.isna()] = MISSING_LABEL
        return labels

    def _fit_woe(self, col: str, labels: pd.Series, y: pd.Series) -> None:
        table = pd.DataFrame({"bin": labels.to_numpy(), "y": y.to_numpy()}).groupby("bin", observed=True)["y"] \
            .agg(total="count", bad="sum")
        table["good"] = table["total"] - table["bad"]
        total_good, total_bad = table["good"].sum(), table["bad"].sum()
        good_share = (table["good"] + self.smoothing) / (total_good + self.smoothing * len(table))
        bad_share = (table["bad"] + self.smoothing) / (total_bad + self.smoothing * len(table))
        table["woe"] = np.log(good_share / bad_share)
        table["iv_part"] = (good_share - bad_share) * table["woe"]
        table["default_rate"] = table["bad"] / table["total"]
        self.woe_maps_[col] = table["woe"].to_dict()
        self.tables_[col] = table.reset_index()
        self.iv_[col] = float(table["iv_part"].sum())

    # ---- transform
    def transform(self, X: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        columns = columns or list(self.woe_maps_)
        out = {}
        for col in columns:
            labels = self._apply_binning(col, X[col])
            mapping = self.woe_maps_[col]
            out[col] = labels.map(lambda v, m=mapping: m.get(v, 0.0)).astype("float32").to_numpy()
        return pd.DataFrame(out, index=X.index)

    # ---- reporting
    def iv_table(self) -> pd.DataFrame:
        """Information value per feature with a conventional strength label."""
        table = pd.DataFrame({"feature": list(self.iv_), "iv": list(self.iv_.values())})
        bins = [-np.inf, 0.02, 0.1, 0.3, config.IV_SUSPICIOUS, np.inf]
        names = ["useless", "weak", "medium", "strong", "suspicious (check leakage)"]
        table["strength"] = pd.cut(table["iv"], bins=bins, labels=names)
        return table.sort_values("iv", ascending=False).reset_index(drop=True)

    def select_features(self, iv_min: float = config.IV_MIN, iv_max: float = config.IV_SUSPICIOUS) -> List[str]:
        """Keep features whose IV is useful but not implausibly high."""
        return [c for c, v in self.iv_.items() if iv_min <= v <= iv_max]


# ------------------------------------------------------------------ GBM frame
def prepare_gbm_frame(X: pd.DataFrame, category_levels: Optional[Dict[str, List]] = None
                      ) -> Tuple[pd.DataFrame, Dict[str, List]]:
    """Convert text columns to pandas categoricals with fixed levels (train levels reused)."""
    out = X.copy()
    levels: Dict[str, List] = dict(category_levels or {})
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            if col not in levels:
                levels[col] = sorted(out[col].dropna().astype(str).unique().tolist())
            out[col] = pd.Categorical(out[col].astype("object").where(out[col].notna(), None).astype(object),
                                      categories=levels[col])
        else:
            out[col] = out[col].astype("float32")
    return out, levels
