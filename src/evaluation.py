"""Model evaluation: discrimination, calibration, KS and cost-aware error analysis."""
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve


def ks_statistic(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between defaulter and non-defaulter score distributions."""
    y_true = np.asarray(y_true)
    return float(ks_2samp(scores[y_true == 1], scores[y_true == 0]).statistic)


def evaluate_scores(y_true, scores) -> Dict[str, float]:
    """ROC-AUC, Gini, KS, Brier score and calibration-in-the-large for one score vector."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    auc = roc_auc_score(y_true, scores)
    return {"ROC-AUC": float(auc), "Gini": float(2 * auc - 1), "KS": ks_statistic(y_true, scores),
            "Brier": float(brier_score_loss(y_true, scores)),
            "Mean PD": float(scores.mean()), "Observed rate": float(y_true.mean())}


def roc_points(y_true, scores):
    """False/true positive rates for plotting."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return fpr, tpr


def calibration_table(y_true, scores, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate in score-quantile bins."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(scores)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), n_bins, labels=False)
    out = frame.groupby("bin").agg(mean_pd=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return out.reset_index()


def confusion_at_threshold(y_true, scores, threshold: float) -> Dict[str, int]:
    """Confusion counts when 'predicted default' means PD >= threshold."""
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true), pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def error_cost_summary(counts: Dict[str, int], loss_per_fn: float, margin_per_fp: float) -> Dict[str, float]:
    """Translate false negatives (missed defaults) and false positives (lost good customers) into money."""
    return {"FN cost": counts["FN"] * loss_per_fn, "FP cost": counts["FP"] * margin_per_fp,
            "Total cost": counts["FN"] * loss_per_fn + counts["FP"] * margin_per_fp}
