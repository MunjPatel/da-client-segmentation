"""
Main pipeline: data → cluster → drivers → profiles → outputs.

Usage:
  python scripts/run_pipeline.py
"""

from __future__ import annotations

import sys
import json
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PROJECT_ROOT.parents[1]  # …/repo root
sys.path.insert(0, str(PROJECTS_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from generate_data import generate_client_panel, FEATURE_COLS
from cluster import assign_segments, select_k
from drivers import get_feature_importance
from profiles import build_profiles, get_playbook

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OUTPUTS = PROJECT_ROOT / "outputs"
DATA    = PROJECT_ROOT / "data"
OUTPUTS.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

N_SEGMENTS = 5
SEED = 42


def main() -> dict:
    # ------------------------------------------------------------------
    # 1. Generate data
    # ------------------------------------------------------------------
    log.info("Generating synthetic client panel (N=5,000)…")
    panel = generate_client_panel(n=5_000, seed=SEED)
    panel.to_parquet(DATA / "client_panel.parquet", index=False)
    panel.to_csv(DATA / "client_panel.csv", index=False)
    log.info("Panel saved: %d clients, %d features", len(panel), len(FEATURE_COLS))

    # ------------------------------------------------------------------
    # 2. K selection (elbow / silhouette)
    # ------------------------------------------------------------------
    log.info("Running k-selection sweep (k=3..8)…")
    k_df = select_k(panel, FEATURE_COLS, k_range=range(3, 9), seed=SEED)
    k_df.to_csv(OUTPUTS / "k_selection.csv", index=False)
    best_k = int(k_df.loc[k_df["silhouette"].idxmax(), "k"])
    log.info("Best k by silhouette: %d (using fixed N_SEGMENTS=%d)", best_k, N_SEGMENTS)

    # ------------------------------------------------------------------
    # 3. Clustering
    # ------------------------------------------------------------------
    log.info("Fitting KMeans + GMM with k=%d…", N_SEGMENTS)
    result = assign_segments(panel, FEATURE_COLS, n_segments=N_SEGMENTS, seed=SEED)
    panel["cluster_kmeans"] = result["kmeans_labels"]
    panel["cluster_gmm"]    = result["gmm_labels"]
    panel["cluster"]        = result["labels"]  # best method

    metrics = result["metrics"]
    log.info(
        "Clustering metrics — KMeans sil=%.3f | GMM sil=%.3f | Best: %s",
        metrics["kmeans_silhouette"], metrics["gmm_silhouette"], result["best_method"],
    )

    # ------------------------------------------------------------------
    # 4. Supervised drivers
    # ------------------------------------------------------------------
    log.info("Fitting supervised drivers (high_value + attrition_risk)…")
    drivers = get_feature_importance(panel, FEATURE_COLS, seed=SEED)

    fi_hv = drivers["high_value"].rename("importance_high_value")
    fi_at = drivers["attrition_risk"].rename("importance_attrition")
    fi_df = pd.concat([fi_hv, fi_at], axis=1).reset_index().rename(columns={"index": "feature"})
    fi_df.to_csv(OUTPUTS / "feature_importance.csv", index=False)

    log.info(
        "Driver AUCs — HighValue: %.3f (%s) | Attrition: %.3f (%s)",
        drivers["high_value_auc"], drivers["high_value_model_name"],
        drivers["attrition_auc"], drivers["attrition_model_name"],
    )

    # ------------------------------------------------------------------
    # 5. Segment profiles
    # ------------------------------------------------------------------
    log.info("Building segment profiles…")
    profiles = build_profiles(panel, result["labels"], FEATURE_COLS)
    profiles.to_csv(OUTPUTS / "segment_profiles.csv", index=False)

    log.info("Segment breakdown:")
    for _, row in profiles.iterrows():
        log.info(
            "  Cluster %d -> %-25s | n=%4d (%.1f%%) | "
            "median AUM=$%s | cash=%.1f%% | attrition=%.1f%%",
            row["cluster"],
            row["segment_label"],
            row["n_clients"],
            row["pct_of_total"] * 100,
            f"{row['aum_median']:,.0f}",
            row["cash_pct_median"] * 100,
            row["attrition_risk_mean"] * 100,
        )

    # Playbooks
    playbooks = {}
    for _, row in profiles.iterrows():
        lbl = row["segment_label"]
        playbooks[lbl] = get_playbook(lbl)

    with open(OUTPUTS / "playbooks.json", "w") as f:
        json.dump(playbooks, f, indent=2)

    # ------------------------------------------------------------------
    # 6. Annotate panel and save
    # ------------------------------------------------------------------
    label_map = profiles.set_index("cluster")["segment_label"].to_dict()
    panel["segment_label"] = panel["cluster"].map(label_map)
    panel.to_parquet(DATA / "client_panel_segmented.parquet", index=False)
    panel.to_csv(DATA / "client_panel_segmented.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Summary artefact
    # ------------------------------------------------------------------
    summary = {
        "n_clients": len(panel),
        "n_segments": N_SEGMENTS,
        "best_cluster_method": result["best_method"],
        "kmeans_silhouette": metrics["kmeans_silhouette"],
        "gmm_silhouette": metrics["gmm_silhouette"],
        "gmm_bic": metrics["gmm_bic"],
        "high_value_auc": drivers["high_value_auc"],
        "attrition_auc": drivers["attrition_auc"],
        "top_hv_driver": fi_hv.index[0],
        "top_attrition_driver": fi_at.index[0],
        "segments": profiles[["cluster", "segment_label", "n_clients",
                               "aum_median", "attrition_risk_mean"]].to_dict(orient="records"),
    }
    with open(OUTPUTS / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("Pipeline complete. Outputs in: %s", OUTPUTS)
    return summary


if __name__ == "__main__":
    summary = main()
    print("\n=== PIPELINE SUMMARY ===")
    print(json.dumps(summary, indent=2, default=str))
