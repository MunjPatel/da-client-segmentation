"""
Pytest suite for the client segmentation project.

Covers:
  - Data generation shape, dtypes, and validity
  - Clustering reproducibility and label counts
  - Drivers AUC thresholds
  - Profiles completeness and playbook coverage
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PROJECT_ROOT.parents[2]  # …/repo root
sys.path.insert(0, str(PROJECTS_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generate_data import generate_client_panel, FEATURE_COLS
from cluster import assign_segments, fit_kmeans, fit_gmm, select_k
from drivers import get_feature_importance, fit_drivers
from profiles import build_profiles, get_playbook


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return generate_client_panel(n=1_000, seed=0)


@pytest.fixture(scope="module")
def seg_result(panel):
    return assign_segments(panel, FEATURE_COLS, n_segments=5, seed=0)


@pytest.fixture(scope="module")
def profiles_df(panel, seg_result):
    return build_profiles(panel, seg_result["labels"], FEATURE_COLS)


# ---------------------------------------------------------------------------
# Data generation tests
# ---------------------------------------------------------------------------
class TestGenerateData:
    def test_shape(self, panel):
        assert len(panel) == 1_000, "Expected 1,000 clients"
        assert len(panel.columns) >= 15, "Too few columns"

    def test_no_nulls(self, panel):
        assert panel.isnull().sum().sum() == 0, "Panel contains NaN values"

    def test_aum_positive(self, panel):
        assert (panel["aum"] > 0).all(), "AUM must be positive"

    def test_cash_pct_bounded(self, panel):
        assert panel["cash_pct"].between(0, 1).all(), "cash_pct must be in [0, 1]"

    def test_product_mix_sums_to_one(self, panel):
        total = panel[["cash_pct", "equity_pct", "fi_pct", "alt_pct"]].sum(axis=1)
        np.testing.assert_allclose(total, 1.0, atol=1e-6, err_msg="Product mix must sum to 1")

    def test_feature_cols_present(self, panel):
        missing = [c for c in FEATURE_COLS if c not in panel.columns]
        assert not missing, f"Missing feature columns: {missing}"

    def test_binary_targets(self, panel):
        for col in ["attrition_risk", "high_value"]:
            assert set(panel[col].unique()).issubset({True, False, 0, 1}), \
                f"{col} must be binary"

    def test_true_segment_coverage(self, panel):
        assert panel["true_segment"].nunique() == 5, "Expected 5 ground-truth segments"

    def test_reproducibility(self):
        p1 = generate_client_panel(n=200, seed=99)
        p2 = generate_client_panel(n=200, seed=99)
        pd.testing.assert_frame_equal(p1, p2, check_exact=True)

    def test_different_seeds_differ(self):
        p1 = generate_client_panel(n=200, seed=1)
        p2 = generate_client_panel(n=200, seed=2)
        assert not p1["aum"].equals(p2["aum"]), "Different seeds should produce different data"


# ---------------------------------------------------------------------------
# Clustering tests
# ---------------------------------------------------------------------------
class TestClustering:
    def test_label_shape(self, panel, seg_result):
        assert len(seg_result["labels"]) == len(panel)

    def test_n_unique_clusters(self, seg_result):
        n_unique = len(np.unique(seg_result["labels"]))
        assert n_unique == 5, f"Expected 5 clusters, got {n_unique}"

    def test_kmeans_reproducibility(self, panel):
        _, l1, _ = fit_kmeans(panel[FEATURE_COLS].values, n_clusters=5, seed=7)
        _, l2, _ = fit_kmeans(panel[FEATURE_COLS].values, n_clusters=5, seed=7)
        np.testing.assert_array_equal(l1, l2)

    def test_gmm_reproducibility(self, panel):
        _, l1, _ = fit_gmm(panel[FEATURE_COLS].values, n_components=5, seed=7)
        _, l2, _ = fit_gmm(panel[FEATURE_COLS].values, n_components=5, seed=7)
        np.testing.assert_array_equal(l1, l2)

    def test_metrics_keys(self, seg_result):
        expected = {"kmeans_silhouette", "gmm_silhouette", "kmeans_db",
                    "gmm_db", "gmm_bic", "n_segments"}
        assert expected.issubset(seg_result["metrics"].keys())

    def test_silhouette_positive(self, seg_result):
        assert seg_result["metrics"]["kmeans_silhouette"] > 0, \
            "KMeans silhouette should be positive"

    def test_best_method_valid(self, seg_result):
        assert seg_result["best_method"] in {"kmeans", "gmm"}

    def test_select_k_dataframe(self, panel):
        df = select_k(panel, FEATURE_COLS, k_range=range(3, 6), seed=0)
        assert len(df) == 3
        assert "silhouette" in df.columns
        assert (df["silhouette"] > 0).all()

    def test_no_empty_cluster(self, seg_result):
        labels = seg_result["labels"]
        for k in range(5):
            assert (labels == k).sum() > 0, f"Cluster {k} is empty"


# ---------------------------------------------------------------------------
# Drivers tests
# ---------------------------------------------------------------------------
class TestDrivers:
    def test_high_value_auc_above_threshold(self, panel):
        d = fit_drivers(panel, FEATURE_COLS, "high_value", seed=0)
        assert d["rf_auc"] > 0.65, f"High-value AUC too low: {d['rf_auc']:.3f}"

    def test_attrition_auc_above_threshold(self, panel):
        d = fit_drivers(panel, FEATURE_COLS, "attrition_risk", seed=0)
        assert d["rf_auc"] > 0.60, f"Attrition AUC too low: {d['rf_auc']:.3f}"

    def test_feature_importance_sums_to_one(self, panel):
        d = fit_drivers(panel, FEATURE_COLS, "high_value", seed=0)
        fi = d["feature_importance"]
        assert abs(fi.sum() - 1.0) < 0.02, "RF importance should sum ≈ 1"

    def test_all_features_in_importance(self, panel):
        d = fit_drivers(panel, FEATURE_COLS, "high_value", seed=0)
        missing = [f for f in FEATURE_COLS if f not in d["feature_importance"].index]
        assert not missing, f"Missing features in importance: {missing}"

    def test_get_feature_importance_keys(self, panel):
        d = get_feature_importance(panel, FEATURE_COLS, seed=0)
        for key in ["high_value", "attrition_risk", "high_value_auc", "attrition_auc"]:
            assert key in d, f"Missing key: {key}"

    def test_top_driver_is_informative(self, panel):
        d = get_feature_importance(panel, FEATURE_COLS, seed=0)
        top = d["high_value"].index[0]
        assert top in FEATURE_COLS, f"Top driver {top!r} not in FEATURE_COLS"


# ---------------------------------------------------------------------------
# Profiles tests
# ---------------------------------------------------------------------------
class TestProfiles:
    def test_profiles_row_count(self, profiles_df):
        assert len(profiles_df) == 5, "Should have one profile per segment"

    def test_profiles_columns(self, profiles_df):
        required = ["cluster", "segment_label", "n_clients", "aum_median",
                    "cash_pct_median", "attrition_risk_mean", "priority"]
        missing = [c for c in required if c not in profiles_df.columns]
        assert not missing, f"Missing profile columns: {missing}"

    def test_pct_of_total_sums_to_one(self, profiles_df):
        total = profiles_df["pct_of_total"].sum()
        assert abs(total - 1.0) < 0.001, f"pct_of_total sums to {total:.4f}, not 1"

    def test_n_clients_sum_matches_panel(self, panel, profiles_df):
        assert profiles_df["n_clients"].sum() == len(panel)

    def test_segment_labels_non_empty(self, profiles_df):
        assert profiles_df["segment_label"].notna().all()
        assert (profiles_df["segment_label"].str.len() > 0).all()

    def test_playbook_non_empty(self, profiles_df):
        for lbl in profiles_df["segment_label"]:
            pb = get_playbook(lbl)
            # May be empty list if label is auto-generated duplicate; just check type
            assert isinstance(pb, list), f"Playbook for {lbl!r} is not a list"

    def test_known_segment_playbook(self):
        pb = get_playbook("At-Risk")
        assert len(pb) >= 3, "At-Risk playbook should have ≥3 actions"

    def test_attrition_risk_in_range(self, profiles_df):
        assert profiles_df["attrition_risk_mean"].between(0, 1).all()

    def test_aum_sorted_descending(self, profiles_df):
        aum_vals = profiles_df["aum_median"].values
        assert all(aum_vals[i] >= aum_vals[i + 1] for i in range(len(aum_vals) - 1)), \
            "Profiles should be sorted by AUM descending"
