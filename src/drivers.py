"""
Supervised drivers analysis.

Two classification tasks:
  1. High-value prediction  (what features predict a client being high-value?)
  2. Attrition risk prediction (what features predict attrition risk?)

Models: RandomForest + LightGBM (soft fallback if lgbm unavailable).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False


def _cv_roc(clf, X, y, seed: int = 42) -> float:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(np.mean(scores))


def fit_drivers(
    df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int = 42,
) -> dict:
    """
    Fit Random Forest and optionally LightGBM on a binary target.

    Returns dict with:
      - 'feature_importance'  : pd.Series (mean of RF + LGBM if available)
      - 'rf_model'            : fitted RandomForestClassifier
      - 'rf_auc'              : 5-fold CV ROC-AUC
      - 'lgbm_auc'            : 5-fold CV ROC-AUC (None if unavailable)
      - 'best_model'          : best fitted model
      - 'best_model_name'     : str
      - 'best_auc'            : float
    """
    X = df[feature_cols].values
    y = df[target].values.astype(int)

    if y.sum() < 10:
        raise ValueError(f"Too few positive examples for target '{target}': {y.sum()}")

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X, y)
    rf_auc = _cv_roc(rf, X, y, seed)
    rf_importance = pd.Series(rf.feature_importances_, index=feature_cols)

    lgbm_auc = None
    lgbm_importance = None
    lgbm_model = None

    if _HAS_LGB:
        lgbm = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
        try:
            lgbm.fit(X, y)
            lgbm_auc = _cv_roc(lgbm, X, y, seed)
            lgbm_importance = pd.Series(
                lgbm.feature_importances_ / lgbm.feature_importances_.sum(),
                index=feature_cols,
            )
            lgbm_model = lgbm
        except Exception:
            pass

    # Combine importances
    if lgbm_importance is not None:
        combined = (rf_importance + lgbm_importance) / 2.0
    else:
        combined = rf_importance

    combined = combined.sort_values(ascending=False)

    # Best model by AUC
    if lgbm_auc is not None and lgbm_auc > rf_auc:
        best_model = lgbm_model
        best_model_name = "LightGBM"
        best_auc = lgbm_auc
    else:
        best_model = rf
        best_model_name = "RandomForest"
        best_auc = rf_auc

    return {
        "feature_importance": combined,
        "rf_model": rf,
        "rf_auc": rf_auc,
        "lgbm_auc": lgbm_auc,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "best_auc": best_auc,
    }


def get_feature_importance(
    df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = 42,
) -> dict[str, pd.Series]:
    """
    Run drivers for both high_value and attrition_risk.

    Returns {'high_value': pd.Series, 'attrition_risk': pd.Series,
             'high_value_auc': float, 'attrition_auc': float}.
    """
    hv = fit_drivers(df, feature_cols, "high_value", seed)
    at = fit_drivers(df, feature_cols, "attrition_risk", seed)

    return {
        "high_value": hv["feature_importance"],
        "attrition_risk": at["feature_importance"],
        "high_value_auc": hv["best_auc"],
        "attrition_auc": at["best_auc"],
        "high_value_model": hv["best_model"],
        "attrition_model": at["best_model"],
        "high_value_model_name": hv["best_model_name"],
        "attrition_model_name": at["best_model_name"],
    }
