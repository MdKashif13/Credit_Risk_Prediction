"""End-to-end orchestration shared by the CLI (main.py) and the Streamlit app.

`run_pipeline` trains models once; `evaluate_policy` re-applies routing
thresholds, fairness audit and decision queue cheaply (used by the sliders).
"""
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config
from src import analysis, data_loader, evaluation, explainability, fairness, modeling, policy
from src import feature_engineering as fe
from src import preprocessing as pp
from src.utils import get_logger

log = get_logger(__name__)
Progress = Optional[Callable[[float, str], None]]
EDA_ROWS = 60_000  # rows kept in memory for the interactive EDA tab


def _tick(progress: Progress, fraction: float, message: str) -> None:
    log.info(message)
    if progress:
        progress(fraction, message)


def prepare_data(df: pd.DataFrame, target: str, payments_per_year: float = config.PAYMENTS_PER_YEAR) -> pd.DataFrame:
    """Clean known data issues and add engineered features; target coerced to int."""
    data = fe.add_engineered_features(fe.clean_raw_values(df), payments_per_year)
    data[target] = pd.to_numeric(data[target]).astype("int8")
    return data


def run_pipeline(df: pd.DataFrame, target: str, id_col: Optional[str] = None,
                 time_col: Optional[str] = None, max_rows: Optional[int] = None,
                 extra_exclude: Optional[List[str]] = None, progress: Progress = None,
                 payments_per_year: float = config.PAYMENTS_PER_YEAR) -> Dict:
    """Validate, engineer, split, train both models, score and evaluate."""
    data_loader.validate_dataset(df, target)
    _tick(progress, 0.05, "Cleaning data and engineering features")
    data = prepare_data(df, target, payments_per_year)
    n_full = len(data)
    overview = analysis.dataset_overview(data, target)
    missing = analysis.missing_table(data, 25)
    data = pp.stratified_sample(data, target, max_rows)
    eda = pp.stratified_sample(data, target, EDA_ROWS)

    cols = fe.select_predictors(data, target, id_col, (extra_exclude or []) + ([time_col] if time_col else []))
    predictors = cols["predictors"]
    if not predictors:
        raise data_loader.DataValidationError("No usable predictor columns remain after exclusions.")

    _tick(progress, 0.12, "Splitting into train / validation / test")
    parts = pp.split_data(data, target, time_col)
    split_mode = parts.pop("mode")
    train, valid, test = parts["train"], parts["valid"], parts["test"]

    _tick(progress, 0.2, "Training WoE scorecard and gradient boosting (this can take a minute)")
    bundle = modeling.train_models(train[predictors], train[target], valid[predictors], valid[target])

    _tick(progress, 0.7, "Scoring validation and test sets")
    scores = {}
    for split_name, frame in (("valid", valid), ("test", test)):
        X = frame[predictors]
        scores[split_name] = {"Scorecard (WoE-LR)": modeling.predict_scorecard(bundle, X),
                              "Gradient Boosting": modeling.predict_gbm(bundle, X)}
    metrics = {name: {s: evaluation.evaluate_scores(frame[target], scores[s][name])
                      for s, frame in (("valid", valid), ("test", test))}
               for name in scores["test"]}
    primary = max(metrics, key=lambda m: metrics[m]["valid"]["ROC-AUC"])  # chosen on validation only

    _tick(progress, 0.8, "Computing explainability and diagnostics")
    y_test = test[target].to_numpy()
    results = {
        "target": target, "id_col": id_col, "overview": overview, "missing": missing, "eda": eda,
        "payments_per_year": payments_per_year, "time_col": time_col, "predictors": predictors,
        "excluded": cols, "split_mode": split_mode, "n_full": n_full, "n_used": len(data),
        "sizes": {k: len(v) for k, v in parts.items()},
        "bundle": bundle, "train": train, "valid": valid, "test": test,
        "scores": scores, "metrics": metrics, "primary_model": primary,
        "roc": {n: evaluation.roc_points(y_test, s) for n, s in scores["test"].items()},
        "calibration": {n: evaluation.calibration_table(y_test, s) for n, s in scores["test"].items()},
        "iv_table": bundle.encoder.iv_table(),
        "scorecard_importance": explainability.global_importance(bundle),
        "gbm_importance": _gbm_importance(bundle, test, predictors, target),
        "engineered": [c for c in data.columns if c in {
            "Installment_to_Income", "Credit_to_Income", "Credit_to_Goods", "Employment_Years",
            "Recent_Credit_Inquiries", "Thin_File_Flag", "Social_Circle_Default_Ratio",
            "Employment_Not_Reported"}],
    }
    _tick(progress, 1.0, "Done")
    return results


def _gbm_importance(bundle, test: pd.DataFrame, predictors: List[str], target: str,
                    n_rows: int = 3000, n_top: int = 25) -> pd.DataFrame:
    """Permutation importance (drop in ROC-AUC) of the gradient-boosting model on a test subsample."""
    sample = test.sample(min(n_rows, len(test)), random_state=config.RANDOM_STATE)
    frame, _ = pp.prepare_gbm_frame(sample[predictors], bundle.gbm_levels)
    candidates = (bundle.encoder.iv_table().head(n_top * 2)["feature"].tolist())
    candidates = [c for c in candidates if c in predictors][:n_top]
    perm = permutation_importance(bundle.gbm, frame, sample[target], scoring="roc_auc", n_repeats=2,
                                  random_state=config.RANDOM_STATE, n_jobs=1)
    table = pd.DataFrame({"feature": predictors, "auc_drop": perm.importances_mean})
    return table.sort_values("auc_drop", ascending=False).reset_index(drop=True)


def evaluate_policy(results: Dict, model_name: str, approve_below: float, decline_above: float,
                    audit_columns: Optional[List[str]] = None, queue_size: int = 300) -> Dict:
    """Apply routing thresholds to the test set and derive KPIs, fairness audit and decision queue."""
    test, target = results["test"], results["target"]
    y = test[target].to_numpy()
    pds = results["scores"]["test"][model_name]
    tiers = policy.assign_tiers(pds, approve_below, decline_above)
    exposure = test["AMT_CREDIT"].to_numpy() if "AMT_CREDIT" in test.columns else None
    approved = (tiers.astype(str) != policy.TIER_DECLINE).to_numpy()

    audit_columns = audit_columns if audit_columns is not None else fairness.default_audit_columns(list(test.columns))
    out = {
        "tiers": tiers, "pd": pds, "summary": policy.tier_summary(y, pds, tiers),
        "impact": policy.business_impact(y, tiers, exposure),
        "fairness": fairness.run_fairness_audit(test, approved, audit_columns, y),
        "confusion": evaluation.confusion_at_threshold(y, pds, decline_above),
        "grades": analysis.assign_risk_grades(pds),
    }
    dti_col = "Installment_to_Income" if "Installment_to_Income" in test.columns else None
    if dti_col:
        out["risk_matrix"] = analysis.risk_band_matrix(test[dti_col], out["grades"], y)
        out["dti_policy"] = policy.high_dti_policy(test[dti_col], y)
    out["queue"] = build_decision_queue(results, out, queue_size)
    return out


def build_decision_queue(results: Dict, pol: Dict, size: int = 300) -> pd.DataFrame:
    """Manual-review applications ordered by PD, each with scorecard reason codes."""
    test, bundle = results["test"], results["bundle"]
    mask = (pol["tiers"].astype(str) == policy.TIER_REVIEW).to_numpy()
    if not mask.any():
        return pd.DataFrame(columns=["application", "predicted_pd", "tier", "top_reasons"])
    idx = np.where(mask)[0]
    idx = idx[np.argsort(-pol["pd"][idx])][:size]
    subset = test.iloc[idx]
    contrib = explainability.contribution_matrix(bundle, subset[results["predictors"]])
    id_col = results.get("id_col")
    ids = subset[id_col].to_numpy() if id_col and id_col in subset.columns else idx
    return pd.DataFrame({"application": ids, "predicted_pd": pol["pd"][idx], "tier": policy.TIER_REVIEW,
                         "top_reasons": explainability.top_reason_codes(contrib)})


def reason_codes_for_declined(results: Dict, pol: Dict, size: int = 200) -> pd.DataFrame:
    """Adverse-action notices for the highest-risk auto-declined applications."""
    test, bundle = results["test"], results["bundle"]
    mask = (pol["tiers"].astype(str) == policy.TIER_DECLINE).to_numpy()
    idx = np.where(mask)[0]
    idx = idx[np.argsort(-pol["pd"][idx])][:size]
    if len(idx) == 0:
        return pd.DataFrame(columns=["application", "predicted_pd", "adverse_action_reasons"])
    subset = test.iloc[idx]
    contrib = explainability.contribution_matrix(bundle, subset[results["predictors"]])
    id_col = results.get("id_col")
    ids = subset[id_col].to_numpy() if id_col and id_col in subset.columns else idx
    return pd.DataFrame({"application": ids, "predicted_pd": pol["pd"][idx],
                         "adverse_action_reasons": explainability.top_reason_codes(contrib)})
