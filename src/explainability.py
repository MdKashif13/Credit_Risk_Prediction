"""Adverse-action reason codes from the WoE logistic-regression scorecard."""
from typing import List

import numpy as np
import pandas as pd

import config
from src.modeling import ModelBundle

REASON_TEXT = {
    "EXT_SOURCE_1": "Low external credit score (source 1)",
    "EXT_SOURCE_2": "Low external credit score (source 2)",
    "EXT_SOURCE_3": "Low external credit score (source 3)",
    "Credit_to_Income": "Requested loan is large relative to income",
    "Installment_to_Income": "Monthly instalment is high relative to income",
    "Credit_to_Goods": "Loan exceeds the price of the financed goods",
    "Employment_Years": "Short employment history",
    "Employment_Not_Reported": "Employment not reported",
    "Recent_Credit_Inquiries": "Many recent credit inquiries",
    "Thin_File_Flag": "Thin credit file (no bureau history)",
    "AMT_INCOME_TOTAL": "Income level",
    "AMT_CREDIT": "Loan amount requested",
    "AMT_ANNUITY": "Loan instalment size",
    "NAME_EDUCATION_TYPE": "Education level",
    "NAME_INCOME_TYPE": "Income source type",
    "OCCUPATION_TYPE": "Occupation type",
    "ORGANIZATION_TYPE": "Employer organisation type",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Defaults observed in social circle (30 days)",
    "DEF_60_CNT_SOCIAL_CIRCLE": "Defaults observed in social circle (60 days)",
    "REGION_RATING_CLIENT_W_CITY": "Weak region/city rating",
    "REGION_RATING_CLIENT": "Weak region rating",
    "DAYS_LAST_PHONE_CHANGE": "Recent phone number change",
    "DAYS_ID_PUBLISH": "Recently issued identity document",
    "DAYS_REGISTRATION": "Recent registration change",
}


def friendly_name(feature: str) -> str:
    """Human-readable reason text for a feature (falls back to a cleaned column name)."""
    return REASON_TEXT.get(feature, feature.replace("_", " ").capitalize())


def contribution_matrix(bundle: ModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution to log-odds relative to the average applicant.

    contribution_j = coef_j * (WoE_j(applicant) - mean WoE_j). Positive values push
    the applicant towards default and are candidates for reason codes.
    """
    woe = bundle.encoder.transform(X, bundle.scorecard_features)
    coefs = pd.Series(bundle.logreg.coef_[0], index=bundle.scorecard_features)
    return (woe - bundle.woe_means[bundle.scorecard_features]) * coefs


def top_reason_codes(contrib: pd.DataFrame, k: int = config.TOP_REASON_CODES) -> List[str]:
    """Top-k risk-increasing reasons per row, joined as one string."""
    values = contrib.to_numpy()
    names = np.array([friendly_name(c) for c in contrib.columns])
    order = np.argsort(-values, axis=1)[:, :k]
    codes = []
    for row, idx in enumerate(order):
        picked = [names[i] for i in idx if values[row, i] > 0]
        codes.append("; ".join(picked) if picked else "No adverse factors")
    return codes


def global_importance(bundle: ModelBundle) -> pd.DataFrame:
    """Scorecard importance = |coefficient| x std of WoE (needs the stored WoE spread via IV table)."""
    coefs = pd.Series(np.abs(bundle.logreg.coef_[0]), index=bundle.scorecard_features)
    iv = pd.Series(bundle.encoder.iv_)[bundle.scorecard_features]
    out = pd.DataFrame({"feature": coefs.index, "abs_coefficient": coefs.values, "iv": iv.values})
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
