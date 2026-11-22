"""Model training: WoE logistic-regression scorecard and monotonic gradient boosting."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import config
from src.preprocessing import WoEEncoder, prepare_gbm_frame
from src.utils import get_logger

log = get_logger(__name__)


@dataclass
class ModelBundle:
    """Everything needed to score new applications with both models."""
    predictors: List[str]
    encoder: WoEEncoder
    scorecard_features: List[str]
    logreg: LogisticRegression
    gbm: HistGradientBoostingClassifier
    gbm_levels: Dict[str, List]
    calibrator: IsotonicRegression
    woe_means: pd.Series = field(default_factory=pd.Series)
    monotonic_used: Dict[str, int] = field(default_factory=dict)


def train_scorecard(X_train: pd.DataFrame, y_train: pd.Series):
    """Fit WoE bins, keep features with useful IV, fit a regularised logistic regression."""
    encoder = WoEEncoder().fit(X_train, y_train)
    features = encoder.select_features()
    if not features:
        raise ValueError("No predictor reached the minimum information value; check the data.")
    woe_train = encoder.transform(X_train, features)
    model = LogisticRegression(C=config.LOGREG_C, max_iter=500, solver="lbfgs")
    model.fit(woe_train, y_train)
    log.info("Scorecard: %d of %d features kept (IV filter)", len(features), X_train.shape[1])
    return encoder, features, model, woe_train.mean()


def train_gbm(X_train: pd.DataFrame, y_train: pd.Series):
    """Fit histogram gradient boosting with monotonic constraints on trusted features."""
    frame, levels = prepare_gbm_frame(X_train)
    constraints = {c: v for c, v in config.MONOTONIC_CONSTRAINTS.items() if c in frame.columns
                   and pd.api.types.is_numeric_dtype(frame[c])}
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype", monotonic_cst=constraints or None,
        random_state=config.RANDOM_STATE, **config.GBM_PARAMS)
    model.fit(frame, y_train)
    log.info("GBM trained: %d trees, %d monotonic constraints", model.n_iter_, len(constraints))
    return model, levels, constraints


def fit_calibrator(raw_scores: np.ndarray, y_valid: pd.Series) -> IsotonicRegression:
    """Isotonic regression on validation scores so predicted PD matches observed default rates."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0005, y_max=0.999)
    iso.fit(raw_scores, y_valid.to_numpy())
    return iso


def train_models(X_train: pd.DataFrame, y_train: pd.Series,
                 X_valid: pd.DataFrame, y_valid: pd.Series) -> ModelBundle:
    """Train both models on the training split and calibrate the GBM on validation data."""
    encoder, features, logreg, woe_means = train_scorecard(X_train, y_train)
    gbm, levels, constraints = train_gbm(X_train, y_train)
    gbm_valid, _ = prepare_gbm_frame(X_valid, levels)
    calibrator = fit_calibrator(gbm.predict_proba(gbm_valid)[:, 1], y_valid)
    return ModelBundle(list(X_train.columns), encoder, features, logreg, gbm, levels,
                       calibrator, woe_means, constraints)


def predict_scorecard(bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    """Probability of default from the WoE logistic regression."""
    woe = bundle.encoder.transform(X, bundle.scorecard_features)
    return bundle.logreg.predict_proba(woe)[:, 1]


def predict_gbm(bundle: ModelBundle, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
    """Probability of default from gradient boosting (isotonic-calibrated by default)."""
    frame, _ = prepare_gbm_frame(X[bundle.predictors], bundle.gbm_levels)
    raw = bundle.gbm.predict_proba(frame)[:, 1]
    return bundle.calibrator.predict(raw) if calibrated else raw
