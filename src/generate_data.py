"""
Synthetic client panel generator.

Produces a realistic cross-sectional client dataset with five latent
segments inspired by Vanguard's retail distribution model:
  0 – Mass Market          (low AUM, high cash, low engagement)
  1 – Mass Affluent        (mid AUM, balanced mix, moderate digital)
  2 – High Net Worth       (high AUM, complex product mix, high advisor)
  3 – Digital Self-Directed(medium AUM, high digital, low advisor)
  4 – At-Risk              (any AUM tier, elevated cash, fading engagement)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_SPECS: dict[int, dict] = {
    0: dict(
        label="Mass Market",
        n_share=0.30,
        aum_mu=45_000,   aum_sig=20_000,
        tenure_mu=3.2,   tenure_sig=1.5,
        cash_pct_mu=0.28, cash_pct_sig=0.07,
        equity_pct_mu=0.45, equity_pct_sig=0.08,
        alt_pct_mu=0.03,  alt_pct_sig=0.02,
        digital_logins_mu=1.8, digital_logins_sig=1.0,
        app_sessions_mu=2.1,  app_sessions_sig=1.2,
        advisor_calls_mu=0.5, advisor_calls_sig=0.5,
        advisor_meetings_mu=0.3, advisor_meetings_sig=0.3,
        attrition_base=0.18,
    ),
    1: dict(
        label="Mass Affluent",
        n_share=0.30,
        aum_mu=250_000,  aum_sig=80_000,
        tenure_mu=6.5,   tenure_sig=2.5,
        cash_pct_mu=0.14, cash_pct_sig=0.05,
        equity_pct_mu=0.56, equity_pct_sig=0.07,
        alt_pct_mu=0.07,  alt_pct_sig=0.03,
        digital_logins_mu=4.0, digital_logins_sig=1.5,
        app_sessions_mu=5.0,  app_sessions_sig=2.0,
        advisor_calls_mu=2.0, advisor_calls_sig=0.8,
        advisor_meetings_mu=1.2, advisor_meetings_sig=0.5,
        attrition_base=0.08,
    ),
    2: dict(
        label="High Net Worth",
        n_share=0.15,
        aum_mu=1_200_000, aum_sig=400_000,
        tenure_mu=10.0,   tenure_sig=4.0,
        cash_pct_mu=0.07, cash_pct_sig=0.03,
        equity_pct_mu=0.52, equity_pct_sig=0.06,
        alt_pct_mu=0.18,  alt_pct_sig=0.06,
        digital_logins_mu=3.0, digital_logins_sig=1.5,
        app_sessions_mu=3.5,  app_sessions_sig=1.8,
        advisor_calls_mu=5.0, advisor_calls_sig=1.5,
        advisor_meetings_mu=3.5, advisor_meetings_sig=1.0,
        attrition_base=0.04,
    ),
    3: dict(
        label="Digital Self-Directed",
        n_share=0.15,
        aum_mu=180_000,  aum_sig=90_000,
        tenure_mu=4.0,   tenure_sig=2.0,
        cash_pct_mu=0.10, cash_pct_sig=0.04,
        equity_pct_mu=0.65, equity_pct_sig=0.09,
        alt_pct_mu=0.06,  alt_pct_sig=0.03,
        digital_logins_mu=14.0, digital_logins_sig=4.0,
        app_sessions_mu=18.0,  app_sessions_sig=5.0,
        advisor_calls_mu=0.3, advisor_calls_sig=0.3,
        advisor_meetings_mu=0.1, advisor_meetings_sig=0.1,
        attrition_base=0.10,
    ),
    4: dict(
        label="At-Risk",
        n_share=0.10,
        aum_mu=130_000,  aum_sig=90_000,
        tenure_mu=5.0,   tenure_sig=2.5,
        cash_pct_mu=0.38, cash_pct_sig=0.10,
        equity_pct_mu=0.38, equity_pct_sig=0.09,
        alt_pct_mu=0.04,  alt_pct_sig=0.02,
        digital_logins_mu=0.8, digital_logins_sig=0.6,
        app_sessions_mu=0.9,  app_sessions_sig=0.7,
        advisor_calls_mu=0.4, advisor_calls_sig=0.4,
        advisor_meetings_mu=0.2, advisor_meetings_sig=0.2,
        attrition_base=0.32,
    ),
}

N_TOTAL = 5_000


def _clip(arr: np.ndarray, lo: float = 0.0, hi: float = 1e9) -> np.ndarray:
    return np.clip(arr, lo, hi)


def generate_client_panel(
    n: int = N_TOTAL,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame of synthetic clients with ground-truth segment labels."""
    rng = np.random.default_rng(seed)

    frames: list[pd.DataFrame] = []
    client_id = 0

    for seg_id, spec in SEGMENT_SPECS.items():
        n_seg = int(n * spec["n_share"])
        idx = np.arange(client_id, client_id + n_seg)
        client_id += n_seg

        aum = _clip(rng.normal(spec["aum_mu"], spec["aum_sig"], n_seg), 1_000)
        tenure = _clip(rng.normal(spec["tenure_mu"], spec["tenure_sig"], n_seg), 0.1, 40)
        cash_pct = _clip(rng.normal(spec["cash_pct_mu"], spec["cash_pct_sig"], n_seg), 0.01, 0.95)
        equity_pct = _clip(rng.normal(spec["equity_pct_mu"], spec["equity_pct_sig"], n_seg), 0.00, 0.98)
        alt_pct = _clip(rng.normal(spec["alt_pct_mu"], spec["alt_pct_sig"], n_seg), 0.00, 0.50)

        # Normalise product mix so it sums to ~1
        fi_pct = _clip(1.0 - cash_pct - equity_pct - alt_pct, 0.00, 0.98)
        total = cash_pct + equity_pct + fi_pct + alt_pct
        cash_pct /= total
        equity_pct /= total
        fi_pct /= total
        alt_pct /= total

        digital_logins = _clip(rng.normal(spec["digital_logins_mu"], spec["digital_logins_sig"], n_seg), 0)
        app_sessions = _clip(rng.normal(spec["app_sessions_mu"], spec["app_sessions_sig"], n_seg), 0)
        advisor_calls = _clip(rng.normal(spec["advisor_calls_mu"], spec["advisor_calls_sig"], n_seg), 0)
        advisor_meetings = _clip(rng.normal(spec["advisor_meetings_mu"], spec["advisor_meetings_sig"], n_seg), 0)

        # Derived signals
        total_advisor_touches = advisor_calls + advisor_meetings
        digital_engagement_score = (
            0.4 * (digital_logins / 20) + 0.4 * (app_sessions / 25) + 0.2 * (1 - cash_pct)
        ).clip(0, 1)
        log_aum = np.log1p(aum)

        # Attrition flag (probabilistic)
        attrition_prob = (
            spec["attrition_base"]
            + 0.15 * cash_pct
            - 0.05 * (tenure / 10)
            + 0.08 * (1 - digital_engagement_score)
        ).clip(0.01, 0.98)
        attrition_flag = rng.binomial(1, attrition_prob).astype(bool)

        # High-value flag (top-quartile AUM and low cash + good engagement)
        high_value_flag = (
            (aum > np.percentile(aum, 65))
            & (cash_pct < 0.20)
            & (digital_engagement_score > 0.35)
        )

        # Round mix components, then park residual in fi_pct so rows sum to 1.0
        cash_pct = np.round(cash_pct, 4)
        equity_pct = np.round(equity_pct, 4)
        alt_pct = np.round(alt_pct, 4)
        fi_pct = np.round(1.0 - cash_pct - equity_pct - alt_pct, 4)

        df = pd.DataFrame({
            "client_id": [f"C{i:05d}" for i in idx],
            "true_segment": seg_id,
            "true_segment_label": spec["label"],
            "aum": np.round(aum, 0),
            "tenure_years": np.round(tenure, 2),
            "cash_pct": cash_pct,
            "equity_pct": equity_pct,
            "fi_pct": fi_pct,
            "alt_pct": alt_pct,
            "digital_logins_monthly": np.round(digital_logins, 1),
            "app_sessions_monthly": np.round(app_sessions, 1),
            "advisor_calls_annual": np.round(advisor_calls, 1),
            "advisor_meetings_annual": np.round(advisor_meetings, 1),
            "total_advisor_touches": np.round(total_advisor_touches, 1),
            "digital_engagement_score": np.round(digital_engagement_score, 4),
            "log_aum": np.round(log_aum, 4),
            "attrition_risk": attrition_flag,
            "high_value": high_value_flag,
        })
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sample(frac=1, random_state=seed).reset_index(drop=True)
    return panel


FEATURE_COLS = [
    "log_aum",
    "tenure_years",
    "cash_pct",
    "equity_pct",
    "fi_pct",
    "alt_pct",
    "digital_logins_monthly",
    "app_sessions_monthly",
    "advisor_calls_annual",
    "advisor_meetings_annual",
    "digital_engagement_score",
]
