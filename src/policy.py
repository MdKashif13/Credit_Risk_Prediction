"""Decision policy: PD tier routing, threshold suggestion, business impact."""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

import config

TIER_APPROVE, TIER_REVIEW, TIER_DECLINE = "Auto-Approve", "Manual Review", "Auto-Decline"
TIER_ORDER = [TIER_APPROVE, TIER_REVIEW, TIER_DECLINE]


def assign_tiers(pd_scores: np.ndarray, approve_below: float, decline_above: float) -> pd.Series:
    """3-tier routing: PD < approve -> auto-approve, PD > decline -> auto-decline, else review."""
    pd_scores = np.asarray(pd_scores)
    tiers = np.where(pd_scores < approve_below, TIER_APPROVE,
                     np.where(pd_scores > decline_above, TIER_DECLINE, TIER_REVIEW))
    return pd.Series(pd.Categorical(tiers, categories=TIER_ORDER, ordered=True))


def _closest_cutoff(sorted_scores: np.ndarray, target_share: float, side: str) -> float:
    """Score value whose below/above share is closest to `target_share`.

    Calibrated scores contain ties, so plain quantiles can miss the share; searching the
    distinct score values hits the target as closely as the data allow.
    """
    candidates = np.unique(sorted_scores)
    n = len(sorted_scores)
    if side == "below":   # share of scores strictly below the cut-off
        shares = np.searchsorted(sorted_scores, candidates, side="left") / n
    else:                 # share of scores strictly above the cut-off
        shares = 1 - np.searchsorted(sorted_scores, candidates, side="right") / n
    return float(candidates[np.abs(shares - target_share).argmin()])


def suggest_thresholds(pd_scores: np.ndarray, automation_rate: float = config.TARGET_AUTOMATION_RATE,
                       decline_share: float = 0.10) -> Tuple[float, float]:
    """Pick cut-offs so that `automation_rate` of applications are decided automatically.

    The riskiest `decline_share` is auto-declined; the lowest-risk
    (automation_rate - decline_share) share is auto-approved; the rest goes to review.
    """
    ordered = np.sort(np.asarray(pd_scores))
    approve_share = max(automation_rate - decline_share, 0.0)
    approve_below = _closest_cutoff(ordered, approve_share, "below")
    decline_above = _closest_cutoff(ordered, decline_share, "above")
    return approve_below, max(decline_above, approve_below)


def tier_summary(y_true: np.ndarray, pd_scores: np.ndarray, tiers: pd.Series) -> pd.DataFrame:
    """Volume, mean predicted PD and observed default rate per tier."""
    frame = pd.DataFrame({"tier": tiers.to_numpy(), "y": np.asarray(y_true), "pd": np.asarray(pd_scores)})
    frame["tier"] = pd.Categorical(frame["tier"], categories=TIER_ORDER, ordered=True)
    out = frame.groupby("tier", observed=False).agg(applications=("y", "size"), mean_pd=("pd", "mean"),
                                                    observed_default_rate=("y", "mean")).reset_index()
    out["share"] = out["applications"] / max(len(frame), 1)
    return out


def business_impact(y_true: np.ndarray, tiers: pd.Series, exposure: Optional[np.ndarray] = None,
                    lgd: float = config.LGD) -> Dict[str, float]:
    """Headline KPIs: automation, approved-book default rate, credit loss avoided."""
    y = np.asarray(y_true)
    tiers = np.asarray(tiers.astype(str))
    approved_book = tiers != TIER_DECLINE
    auto = tiers != TIER_REVIEW
    impact = {
        "baseline_default_rate": float(y.mean()),
        "approved_book_default_rate": float(y[approved_book].mean()) if approved_book.any() else np.nan,
        "auto_approve_default_rate": float(y[tiers == TIER_APPROVE].mean()) if (tiers == TIER_APPROVE).any() else np.nan,
        "automation_rate": float(auto.mean()),
        "instant_approval_rate": float((tiers == TIER_APPROVE).mean()),
        "decline_rate": float((tiers == TIER_DECLINE).mean()),
        "good_customers_declined": int(((tiers == TIER_DECLINE) & (y == 0)).sum()),
        "defaulters_caught_by_decline": int(((tiers == TIER_DECLINE) & (y == 1)).sum()),
    }
    impact["default_rate_reduction_bps"] = (impact["baseline_default_rate"]
                                            - impact["approved_book_default_rate"]) * 10_000
    if exposure is not None:
        exposure = np.asarray(exposure, dtype="float64")
        caught = (tiers == TIER_DECLINE) & (y == 1)
        impact["credit_loss_avoided"] = float(np.nansum(exposure[caught]) * lgd)
    return impact


def high_dti_policy(dti: pd.Series, y_true: np.ndarray, limit: float = config.HIGH_DTI_LIMIT) -> Dict[str, float]:
    """Share of applicants above the DTI limit (co-signer / collateral rule) and their default rate."""
    mask = (dti > limit).to_numpy()
    y = np.asarray(y_true)
    return {"limit": limit, "share_above_limit": float(mask.mean()),
            "default_rate_above": float(y[mask].mean()) if mask.any() else np.nan,
            "default_rate_below": float(y[~mask].mean()) if (~mask).any() else np.nan}
