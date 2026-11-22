"""Business-driven feature engineering (spec page 2) with safe schema detection.

Every derived feature is only built when its source columns exist, so the same
code works on the Home Credit schema and on other loan datasets.
"""
import re
from typing import Dict, List

import numpy as np
import pandas as pd

import config

DAYS_PER_YEAR = 365.25


def clean_raw_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known data issues listed in the data dictionary (copy returned)."""
    out = df.copy()
    if "DAYS_EMPLOYED" in out.columns:
        sentinel = out["DAYS_EMPLOYED"] == config.DAYS_EMPLOYED_SENTINEL
        out["Employment_Not_Reported"] = sentinel.astype("int8")
        out.loc[sentinel, "DAYS_EMPLOYED"] = np.nan
    if "CODE_GENDER" in out.columns:
        out["CODE_GENDER"] = out["CODE_GENDER"].replace({"XNA": np.nan})
    return out


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Division that returns NaN instead of inf for zero / missing denominators."""
    denominator = denominator.where(denominator > 0)
    return (numerator / denominator).astype("float32")


def add_engineered_features(df: pd.DataFrame, payments_per_year: float = config.PAYMENTS_PER_YEAR) -> pd.DataFrame:
    """Add the engineered features that the available columns allow."""
    out = df.copy()
    cols = out.columns
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(cols):
        # Installment-to-Income = payment * payments_per_year / annual income (spec: 12 for monthly)
        out["Installment_to_Income"] = _safe_ratio(out["AMT_ANNUITY"] * payments_per_year, out["AMT_INCOME_TOTAL"])
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(cols):
        # Debt-to-income proxy: requested principal / annual income, capped at 10x
        out["Credit_to_Income"] = _safe_ratio(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"]).clip(upper=10)
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"} <= set(cols):
        out["Credit_to_Goods"] = _safe_ratio(out["AMT_CREDIT"], out["AMT_GOODS_PRICE"]).clip(upper=3)
    if "DAYS_EMPLOYED" in cols:
        out["Employment_Years"] = (-out["DAYS_EMPLOYED"] / DAYS_PER_YEAR).clip(lower=0).astype("float32")
    bureau = [c for c in cols if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    if bureau:
        # Credit-desperation signal: recent bureau inquiries; thin-file flag: no bureau record at all
        recent = [c for c in ("AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT") if c in cols]
        if recent:
            out["Recent_Credit_Inquiries"] = out[recent].sum(axis=1, min_count=1).astype("float32")
        out["Thin_File_Flag"] = out[bureau].isna().all(axis=1).astype("int8")
    if "DEF_30_CNT_SOCIAL_CIRCLE" in cols and "OBS_30_CNT_SOCIAL_CIRCLE" in cols:
        out["Social_Circle_Default_Ratio"] = _safe_ratio(out["DEF_30_CNT_SOCIAL_CIRCLE"],
                                                         out["OBS_30_CNT_SOCIAL_CIRCLE"])
    return out


def engineered_feature_names(before: pd.DataFrame, after: pd.DataFrame) -> List[str]:
    """Names of columns created by feature engineering."""
    return [c for c in after.columns if c not in before.columns]


def _tokens(column: str) -> List[str]:
    """Lower-case word tokens of a column name (split on non-alphanumerics)."""
    return [t for t in re.split(r"[^a-z0-9]+", column.lower()) if t]


def is_protected(column: str) -> bool:
    """True when a column name looks like a protected demographic attribute.

    Token based, so 'GRACE_PERIOD' is not mistaken for 'race' but 'CODE_GENDER',
    'NAME_FAMILY_STATUS', 'DAYS_BIRTH' and 'applicant_age' are caught.
    """
    tokens = set(_tokens(column))
    non_person = {"car", "vehicle", "asset", "loan", "account", "history", "building", "house",
                  "property", "vintage", "credit", "line", "file", "phone", "region"}
    strong = {"gender", "sex", "race", "religion", "marital", "ethnic", "ethnicity", "nationality", "birth"}
    if tokens & strong:
        return True
    if "age" in tokens and not tokens & non_person:
        return True
    return {"family", "status"} <= tokens


def is_leaky(column: str) -> bool:
    """True when a column name looks like post-origination information."""
    name = column.lower()
    return any(key in name for key in config.LEAKAGE_KEYWORDS)


def select_predictors(df: pd.DataFrame, target: str, id_col: str = None,
                      extra_exclude: List[str] = None) -> Dict[str, List[str]]:
    """Split columns into usable predictors and the reasons others were excluded."""
    extra = set(extra_exclude or [])
    usable, protected, leaky, other = [], [], [], []
    for col in df.columns:
        if col in (target, id_col):
            other.append(col)
        elif is_protected(col):
            protected.append(col)
        elif is_leaky(col):
            leaky.append(col)
        elif col in extra:
            other.append(col)
        else:
            usable.append(col)
    return {"predictors": usable, "protected": protected, "leaky": leaky, "other": other}
