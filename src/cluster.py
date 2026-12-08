"""
Clustering engine: KMeans + GaussianMixture, with model selection via BIC/silhouette.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

N_SEGMENTS = 5


def _scale(X: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def fit_kmeans(
    X: np.ndarray,
    n_clusters: int = N_SEGMENTS,
    seed: int = 42,
) -> tuple[KMeans, np.ndarray, StandardScaler]:
    """Fit KMeans. Returns (model, labels, scaler)."""
    Xs, scaler = _scale(X)
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=20,
        max_iter=500,
        random_state=seed,
    )
    labels = model.fit_predict(Xs)
    return model, labels, scaler


def fit_gmm(
    X: np.ndarray,
    n_components: int = N_SEGMENTS,
    seed: int = 42,
) -> tuple[GaussianMixture, np.ndarray, StandardScaler]:
    """Fit GaussianMixture. Returns (model, labels, scaler)."""
    Xs, scaler = _scale(X)
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=5,
        max_iter=300,
        random_state=seed,
    )
    labels = model.fit_predict(Xs)
    return model, labels, scaler


def assign_segments(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_segments: int = N_SEGMENTS,
    seed: int = 42,
) -> dict:
    """
    Run both KMeans and GMM on the client panel.

    Returns a dict with:
      - 'kmeans_labels'      : np.ndarray
      - 'gmm_labels'         : np.ndarray
      - 'kmeans_model'       : fitted KMeans
      - 'gmm_model'          : fitted GaussianMixture
      - 'scaler'             : StandardScaler (fitted on KMeans)
      - 'metrics'            : dict of evaluation metrics
      - 'best_method'        : 'kmeans' or 'gmm'
      - 'labels'             : labels from the best method
    """
    X = df[feature_cols].values

    km_model, km_labels, scaler = fit_kmeans(X, n_segments, seed)
    gm_model, gm_labels, _     = fit_gmm(X, n_segments, seed)

    Xs = scaler.transform(X)

    km_sil = silhouette_score(Xs, km_labels, sample_size=min(2000, len(Xs)), random_state=seed)
    gm_sil = silhouette_score(Xs, gm_labels, sample_size=min(2000, len(Xs)), random_state=seed)
    km_db  = davies_bouldin_score(Xs, km_labels)
    gm_db  = davies_bouldin_score(Xs, gm_labels)
    gm_bic = gm_model.bic(Xs)

    metrics = {
        "kmeans_silhouette": float(km_sil),
        "gmm_silhouette":    float(gm_sil),
        "kmeans_db":         float(km_db),
        "gmm_db":            float(gm_db),
        "gmm_bic":           float(gm_bic),
        "n_segments":        n_segments,
    }

    # KMeans wins if its silhouette is higher (more compact clusters)
    best_method = "kmeans" if km_sil >= gm_sil else "gmm"
    best_labels = km_labels if best_method == "kmeans" else gm_labels

    return {
        "kmeans_labels": km_labels,
        "gmm_labels":    gm_labels,
        "kmeans_model":  km_model,
        "gmm_model":     gm_model,
        "scaler":        scaler,
        "metrics":       metrics,
        "best_method":   best_method,
        "labels":        best_labels,
    }


def select_k(
    df: pd.DataFrame,
    feature_cols: list[str],
    k_range: range = range(3, 9),
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame of silhouette + inertia scores for each k."""
    X = df[feature_cols].values
    Xs, _ = _scale(X)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(Xs)
        sil = silhouette_score(Xs, labels, sample_size=min(1000, len(Xs)), random_state=seed)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)
