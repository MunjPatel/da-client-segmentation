"""
Streamlit Dashboard – Client Segmentation & Drivers Analysis
Vanguard Distribution-Style Analytics

Run:
  streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = PROJECT_ROOT.parents[2]  # …/repo root
sys.path.insert(0, str(PROJECTS_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from generate_data import generate_client_panel, FEATURE_COLS
from cluster import assign_segments, select_k
from drivers import get_feature_importance
from profiles import build_profiles, get_playbook

try:
    from shared.plot_theme import apply_plotly_theme, COLORS
except ImportError:
    COLORS = {
        "bg": "#0f1419", "panel": "#1a2332", "text": "#e7ecf3",
        "muted": "#8b9bb4", "accent": "#2dd4bf", "accent2": "#38bdf8",
        "warn": "#f59e0b", "danger": "#f87171", "good": "#34d399", "grid": "#243044",
    }
    def apply_plotly_theme(fig):
        fig.update_layout(
            paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
            font=dict(color=COLORS["text"]),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        return fig

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Client Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  body { background-color: #0f1419; }
  .block-container { padding-top: 1rem; }
  .metric-card { background: #1a2332; border-radius: 8px; padding: 12px 18px; }
  h1, h2, h3 { color: #2dd4bf; }
</style>
""", unsafe_allow_html=True)

SEGMENT_COLORS = [
    COLORS["accent"], COLORS["accent2"], COLORS["good"],
    COLORS["warn"], COLORS["danger"],
]

# ---------------------------------------------------------------------------
# Data loading / caching
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Generating client panel…")
def load_data(n: int, seed: int) -> pd.DataFrame:
    return generate_client_panel(n=n, seed=seed)


@st.cache_data(show_spinner="Running segmentation…")
def run_segmentation(n: int, seed: int, n_seg: int):
    panel = load_data(n, seed)
    result = assign_segments(panel, FEATURE_COLS, n_segments=n_seg, seed=seed)
    panel["cluster"]       = result["labels"]
    panel["cluster_kmeans"] = result["kmeans_labels"]
    panel["cluster_gmm"]   = result["gmm_labels"]
    profiles = build_profiles(panel, result["labels"], FEATURE_COLS)
    label_map = profiles.set_index("cluster")["segment_label"].to_dict()
    panel["segment_label"] = panel["cluster"].map(label_map)
    drivers = get_feature_importance(panel, FEATURE_COLS, seed=seed)
    k_df = select_k(panel, FEATURE_COLS, k_range=range(3, 9), seed=seed)
    return panel, profiles, result["metrics"], drivers, k_df


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Controls")
    n_clients  = st.slider("N Clients", 1_000, 10_000, 5_000, step=500)
    n_segments = st.slider("N Segments", 3, 8, 5)
    seed       = st.number_input("Random Seed", value=42, step=1)
    st.divider()
    st.markdown("**Vanguard Distribution Analytics**")
    st.markdown("KMeans + GMM clustering with supervised drivers.")

panel, profiles, metrics, drivers, k_df = run_segmentation(n_clients, seed, n_segments)
seg_labels = profiles["segment_label"].tolist()

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.title("📊 Client Segmentation & Drivers Analysis")
st.markdown(
    "**Distribution-style analytics** · KMeans / GMM clustering · "
    "Supervised drivers (high-value & attrition risk) · Playbook recommendations"
)

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Clients",   f"{len(panel):,}")
col2.metric("Segments",        n_segments)
col3.metric("Best Method",     metrics["best_method"].upper())
col4.metric("KM Silhouette",   f"{metrics['kmeans_silhouette']:.3f}")
col5.metric("HighValue AUC",   f"{drivers['high_value_auc']:.3f}")

st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Segment Overview",
    "🔍 Cluster Explorer",
    "📈 K Selection",
    "🎯 Drivers Analysis",
    "📋 Playbooks",
])

# ── Tab 1: Segment Overview ─────────────────────────────────────────────────
with tab1:
    st.subheader("Segment Profiles at a Glance")

    # Summary table
    display_cols = [
        "segment_label", "n_clients", "pct_of_total",
        "aum_median", "cash_pct_median", "equity_pct_median", "alt_pct_median",
        "digital_engagement_score_median", "total_advisor_touches_median",
        "attrition_risk_mean", "high_value_mean", "priority", "attrition_tier",
    ]
    present = [c for c in display_cols if c in profiles.columns]
    styled = profiles[present].copy()
    styled["pct_of_total"] = (styled["pct_of_total"] * 100).round(1).astype(str) + "%"
    styled["aum_median"] = styled["aum_median"].apply(lambda x: f"${x:,.0f}")
    for c in ["cash_pct_median", "equity_pct_median", "alt_pct_median",
              "attrition_risk_mean", "high_value_mean"]:
        if c in styled.columns:
            styled[c] = (styled[c] * 100).round(1).astype(str) + "%"
    styled.columns = [c.replace("_", " ").title() for c in styled.columns]
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # AUM Distribution by segment
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            panel, x="segment_label", y="aum",
            color="segment_label",
            color_discrete_sequence=SEGMENT_COLORS,
            title="AUM Distribution by Segment",
            labels={"aum": "AUM ($)", "segment_label": "Segment"},
        )
        fig.update_layout(showlegend=False)
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        aum_share = profiles[["segment_label", "n_clients"]].copy()
        fig2 = px.pie(
            aum_share, values="n_clients", names="segment_label",
            title="Client Count by Segment",
            color_discrete_sequence=SEGMENT_COLORS,
            hole=0.4,
        )
        apply_plotly_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    # Radar chart for segment fingerprints
    st.subheader("Segment Fingerprints (Normalised Medians)")
    radar_features = [
        "cash_pct_median", "equity_pct_median", "digital_engagement_score_median",
        "total_advisor_touches_median", "tenure_years_median",
    ]
    radar_labels = ["Cash%", "Equity%", "Digital Eng.", "Advisor Touches", "Tenure"]
    radar_present = [c for c in radar_features if c in profiles.columns]

    if len(radar_present) >= 3:
        radar_data = profiles[["segment_label"] + radar_present].copy()
        for c in radar_present:
            col_max = radar_data[c].max()
            radar_data[c] = radar_data[c] / (col_max + 1e-9)

        fig_radar = go.Figure()
        for i, (_, row) in enumerate(radar_data.iterrows()):
            vals = [row[c] for c in radar_present]
            vals += vals[:1]
            theta = radar_labels[:len(radar_present)] + radar_labels[:1]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=theta,
                name=row["segment_label"],
                fill="toself",
                line=dict(color=SEGMENT_COLORS[i % len(SEGMENT_COLORS)]),
                opacity=0.7,
            ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1],
                                gridcolor=COLORS["grid"], color=COLORS["muted"]),
                angularaxis=dict(gridcolor=COLORS["grid"], color=COLORS["text"]),
                bgcolor=COLORS["panel"],
            ),
            title="Segment Fingerprints",
            paper_bgcolor=COLORS["bg"],
            font=dict(color=COLORS["text"]),
        )
        st.plotly_chart(fig_radar, use_container_width=True)


# ── Tab 2: Cluster Explorer ──────────────────────────────────────────────────
with tab2:
    st.subheader("2D Cluster Explorer")

    dim_opts = ["log_aum", "cash_pct", "digital_engagement_score",
                "tenure_years", "total_advisor_touches", "equity_pct"]
    dim_opts = [d for d in dim_opts if d in panel.columns]

    c1, c2 = st.columns(2)
    x_dim = c1.selectbox("X Axis", dim_opts, index=0)
    y_dim = c2.selectbox("Y Axis", dim_opts, index=1)

    sample = panel.sample(min(2000, len(panel)), random_state=seed)
    fig_scatter = px.scatter(
        sample, x=x_dim, y=y_dim,
        color="segment_label",
        color_discrete_sequence=SEGMENT_COLORS,
        opacity=0.6,
        title=f"{x_dim} vs {y_dim} by Segment",
        hover_data=["client_id", "aum", "attrition_risk", "high_value"],
    )
    apply_plotly_theme(fig_scatter)
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Attrition vs High Value heatmap per segment
    st.subheader("Attrition Risk vs High-Value Rate")
    hv_at = profiles[["segment_label", "attrition_risk_mean", "high_value_mean"]].copy()
    hv_at.columns = ["Segment", "Attrition Risk", "High Value Rate"]
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        name="Attrition Risk", x=hv_at["Segment"], y=hv_at["Attrition Risk"],
        marker_color=COLORS["danger"],
    ))
    fig_bar.add_trace(go.Bar(
        name="High Value Rate", x=hv_at["Segment"], y=hv_at["High Value Rate"],
        marker_color=COLORS["good"],
    ))
    fig_bar.update_layout(
        barmode="group", title="Attrition Risk vs High-Value Rate by Segment",
        yaxis_tickformat=".0%",
    )
    apply_plotly_theme(fig_bar)
    st.plotly_chart(fig_bar, use_container_width=True)


# ── Tab 3: K Selection ───────────────────────────────────────────────────────
with tab3:
    st.subheader("Optimal K Selection – Elbow & Silhouette")

    c1, c2 = st.columns(2)
    with c1:
        fig_elbow = px.line(
            k_df, x="k", y="inertia", markers=True,
            title="Elbow Plot (Inertia vs k)",
            labels={"inertia": "Within-Cluster Inertia", "k": "Number of Clusters"},
            color_discrete_sequence=[COLORS["accent"]],
        )
        apply_plotly_theme(fig_elbow)
        st.plotly_chart(fig_elbow, use_container_width=True)

    with c2:
        fig_sil = px.line(
            k_df, x="k", y="silhouette", markers=True,
            title="Silhouette Score vs k",
            labels={"silhouette": "Silhouette Score", "k": "Number of Clusters"},
            color_discrete_sequence=[COLORS["good"]],
        )
        apply_plotly_theme(fig_sil)
        st.plotly_chart(fig_sil, use_container_width=True)

    best_k = int(k_df.loc[k_df["silhouette"].idxmax(), "k"])
    st.info(f"📌 Best k by silhouette: **{best_k}** | Current dashboard using k={n_segments}")
    st.dataframe(k_df.round(4), use_container_width=True, hide_index=True)

    # GMM vs KMeans comparison
    st.subheader("KMeans vs GMM Cluster Quality")
    comp = pd.DataFrame({
        "Method": ["KMeans", "GMM"],
        "Silhouette": [metrics["kmeans_silhouette"], metrics["gmm_silhouette"]],
        "Davies-Bouldin": [metrics["kmeans_db"], metrics["gmm_db"]],
    })
    fig_comp = px.bar(
        comp.melt(id_vars="Method"), x="Method", y="value",
        color="variable", barmode="group",
        title="Cluster Quality Metrics: KMeans vs GMM",
        color_discrete_sequence=[COLORS["accent"], COLORS["accent2"]],
    )
    apply_plotly_theme(fig_comp)
    st.plotly_chart(fig_comp, use_container_width=True)


# ── Tab 4: Drivers Analysis ──────────────────────────────────────────────────
with tab4:
    st.subheader("Feature Drivers: High-Value & Attrition Risk")

    fi_hv = drivers["high_value"].reset_index()
    fi_hv.columns = ["Feature", "Importance"]
    fi_at = drivers["attrition_risk"].reset_index()
    fi_at.columns = ["Feature", "Importance"]

    c1, c2 = st.columns(2)
    with c1:
        fig_hv = px.bar(
            fi_hv.sort_values("Importance"), x="Importance", y="Feature",
            orientation="h", title=f"High-Value Drivers (AUC={drivers['high_value_auc']:.3f})",
            color="Importance", color_continuous_scale=["#243044", COLORS["good"]],
        )
        apply_plotly_theme(fig_hv)
        st.plotly_chart(fig_hv, use_container_width=True)

    with c2:
        fig_at = px.bar(
            fi_at.sort_values("Importance"), x="Importance", y="Feature",
            orientation="h", title=f"Attrition Risk Drivers (AUC={drivers['attrition_auc']:.3f})",
            color="Importance", color_continuous_scale=["#243044", COLORS["danger"]],
        )
        apply_plotly_theme(fig_at)
        st.plotly_chart(fig_at, use_container_width=True)

    # Model details
    with st.expander("📋 Model Details"):
        st.markdown(f"""
| Target | Model | CV ROC-AUC |
|--------|-------|-----------|
| High-Value | {drivers['high_value_model_name']} | {drivers['high_value_auc']:.4f} |
| Attrition Risk | {drivers['attrition_model_name']} | {drivers['attrition_auc']:.4f} |

**Features used:** {', '.join(FEATURE_COLS)}
        """)

    # Cash vs Attrition scatter
    st.subheader("Cash% vs Attrition Risk (colour = segment)")
    fig_ca = px.scatter(
        panel.sample(min(1500, len(panel)), random_state=seed),
        x="cash_pct", y="digital_engagement_score",
        color="segment_label",
        symbol="attrition_risk",
        color_discrete_sequence=SEGMENT_COLORS,
        title="Cash% vs Digital Engagement · Symbol = Attrition Risk",
        labels={"cash_pct": "Cash %", "digital_engagement_score": "Digital Engagement"},
        opacity=0.65,
    )
    apply_plotly_theme(fig_ca)
    st.plotly_chart(fig_ca, use_container_width=True)


# ── Tab 5: Playbooks ─────────────────────────────────────────────────────────
with tab5:
    st.subheader("Segment Playbooks & Recommendations")

    selected_seg = st.selectbox("Select Segment", seg_labels)
    seg_row = profiles[profiles["segment_label"] == selected_seg].iloc[0]

    # Segment stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", f"{seg_row['n_clients']:,}")
    c2.metric("Median AUM", f"${seg_row['aum_median']:,.0f}")
    c3.metric("Attrition Risk", f"{seg_row['attrition_risk_mean']*100:.1f}%")
    c4.metric("Priority", seg_row.get("priority", "—"))

    if "description" in seg_row and seg_row["description"]:
        st.info(seg_row["description"])

    playbook = get_playbook(selected_seg)
    if playbook:
        st.subheader("📌 Recommended Actions")
        for i, action in enumerate(playbook, 1):
            st.markdown(f"**{i}.** {action}")
    else:
        st.warning("No playbook available for this auto-labelled segment.")

    # All segments side by side
    st.divider()
    st.subheader("All Segment Playbooks")
    cols = st.columns(min(len(seg_labels), 3))
    for i, lbl in enumerate(seg_labels):
        with cols[i % len(cols)]:
            st.markdown(f"**{lbl}**")
            pb = get_playbook(lbl)
            if pb:
                for act in pb[:3]:
                    st.markdown(f"• {act}")
            st.markdown("")
