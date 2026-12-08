"""
Segment profiles and playbook recommendations.

Each discovered cluster is mapped to a business label using a heuristic
signature based on median AUM, cash%, and digital engagement score.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Canonical segment taxonomy (Vanguard distribution-inspired)
# ---------------------------------------------------------------------------
_SEGMENT_TAXONOMY = {
    "Mass Market": {
        "description": (
            "Smaller-balance clients with elevated cash drag, "
            "below-average engagement, and limited product diversification."
        ),
        "playbook": [
            "Automate low-cost rebalancing nudges via mobile to reduce cash drag.",
            "Deploy robo-advisory onboarding for equity allocation education.",
            "Target quarterly digital check-ins to prevent silent attrition.",
            "Promote low-expense index funds as first-step equity exposure.",
            "Flag for advisor review if cash% exceeds 30% for >90 days.",
        ],
        "priority": "Efficiency",
        "attrition_tier": "High",
    },
    "Mass Affluent": {
        "description": (
            "Mid-tier clients with balanced product mix and growing digital "
            "engagement, strong candidates for deeper wallet-share."
        ),
        "playbook": [
            "Introduce tax-loss harvesting proposals at mid-year review.",
            "Cross-sell fixed-income laddering for interest-rate resilience.",
            "Schedule bi-annual advisor meetings to deepen relationships.",
            "Offer personalized goal-planning tools (retirement runway, college).",
            "Monitor trailing 12-month AUM growth; flag declines >10% for outreach.",
        ],
        "priority": "Growth",
        "attrition_tier": "Medium",
    },
    "High Net Worth": {
        "description": (
            "High-AUM clients with complex, multi-asset portfolios, frequent "
            "advisor interaction, and lowest cash drag."
        ),
        "playbook": [
            "Assign dedicated relationship manager with quarterly in-person reviews.",
            "Propose alternatives allocation (private credit, real assets) up to 20%.",
            "Run estate-planning and trust services cross-sell at year 7+ tenure.",
            "Provide bespoke performance attribution reports monthly.",
            "Conduct annual fee-sensitivity analysis to pre-empt competitive risk.",
        ],
        "priority": "Retention & Deepening",
        "attrition_tier": "Low",
    },
    "Digital Self-Directed": {
        "description": (
            "Tech-savvy, high-frequency digital users who prefer low-touch "
            "self-service, with equity-heavy allocations and minimal advisor contact."
        ),
        "playbook": [
            "Provide advanced trading dashboards and portfolio analytics in-app.",
            "Surface AI-driven market insights and ETF screeners proactively.",
            "Respect low-touch preference; advisor outreach only on lifecycle events.",
            "Promote cash-sweep and smart dividend reinvestment automations.",
            "A/B test push-notification strategies to sustain engagement spikes.",
        ],
        "priority": "Digital Enhancement",
        "attrition_tier": "Medium",
    },
    "At-Risk": {
        "description": (
            "Clients showing warning signs: high cash%, declining digital activity, "
            "and infrequent advisor contact regardless of AUM tier."
        ),
        "playbook": [
            "Trigger 30-day re-engagement campaign: personalised email + push.",
            "Offer complimentary portfolio health-check call within 2 weeks.",
            "Flag to advisor for outbound contact before next quarter-end.",
            "Present competitive fee comparison to rebut cost concerns pre-emptively.",
            "Escalate to senior advisor if no engagement after two outreach attempts.",
        ],
        "priority": "Retention / Rescue",
        "attrition_tier": "Critical",
    },
}

_LABEL_ORDER = ["Mass Market", "Mass Affluent", "High Net Worth",
                "Digital Self-Directed", "At-Risk"]


def _classify_segment(row: pd.Series) -> str:
    """Heuristic segment labelling from median cluster stats."""
    aum  = row["aum_median"]
    cash = row["cash_pct_median"]
    dig  = row["digital_engagement_score_median"]
    adv  = row["total_advisor_touches_median"]
    logins = row.get("digital_logins_monthly_median", dig * 20)

    # At-Risk: high cash AND very low engagement
    if cash > 0.28 and dig < 0.25:
        return "At-Risk"
    # HNW: very high AUM
    if aum > 700_000:
        return "High Net Worth"
    # Digital: high logins, low advisor
    if logins > 8 and adv < 1.5:
        return "Digital Self-Directed"
    # Mass Market: low AUM
    if aum < 80_000:
        return "Mass Market"
    # Default
    return "Mass Affluent"


def build_profiles(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compute per-segment summary statistics and assign business labels.

    Returns a DataFrame with one row per cluster (segment).
    """
    df = df.copy()
    df["cluster"] = labels

    num_cols = [
        "aum", "tenure_years", "cash_pct", "equity_pct", "fi_pct", "alt_pct",
        "digital_logins_monthly", "app_sessions_monthly",
        "advisor_calls_annual", "advisor_meetings_annual",
        "total_advisor_touches", "digital_engagement_score",
    ]
    agg = {c: ["median", "mean", "std"] for c in num_cols if c in df.columns}
    agg["client_id"] = "count"
    agg["attrition_risk"] = "mean"
    agg["high_value"] = "mean"

    grouped = df.groupby("cluster").agg(agg)
    grouped.columns = ["_".join(c).strip("_") for c in grouped.columns]
    grouped = grouped.rename(columns={"client_id_count": "n_clients"})
    grouped["pct_of_total"] = grouped["n_clients"] / grouped["n_clients"].sum()

    # Flatten for classification
    grouped["segment_label"] = grouped.apply(_classify_segment, axis=1)

    # De-duplicate labels (if two clusters map to same label, suffix them)
    seen: dict[str, int] = {}
    final_labels = []
    for lbl in grouped["segment_label"]:
        if lbl not in seen:
            seen[lbl] = 0
            final_labels.append(lbl)
        else:
            seen[lbl] += 1
            final_labels.append(f"{lbl} ({seen[lbl]+1})")
    grouped["segment_label"] = final_labels

    grouped = grouped.reset_index()

    # Attach playbook
    grouped["priority"] = grouped["segment_label"].map(
        lambda x: _SEGMENT_TAXONOMY.get(x, {}).get("priority", "Review")
    )
    grouped["attrition_tier"] = grouped["segment_label"].map(
        lambda x: _SEGMENT_TAXONOMY.get(x, {}).get("attrition_tier", "Unknown")
    )
    grouped["description"] = grouped["segment_label"].map(
        lambda x: _SEGMENT_TAXONOMY.get(x, {}).get("description", "")
    )

    # Sort by AUM descending
    grouped = grouped.sort_values("aum_median", ascending=False).reset_index(drop=True)
    return grouped


def get_playbook(segment_label: str) -> list[str]:
    """Return ordered list of playbook actions for a segment."""
    taxonomy = _SEGMENT_TAXONOMY.get(segment_label, {})
    return taxonomy.get("playbook", ["No playbook available for this segment."])
