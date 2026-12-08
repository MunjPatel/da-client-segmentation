"""Client Segmentation & Drivers Analysis – Vanguard distribution-style."""

from .generate_data import generate_client_panel
from .cluster import fit_kmeans, fit_gmm, assign_segments
from .drivers import fit_drivers, get_feature_importance
from .profiles import build_profiles, get_playbook

__all__ = [
    "generate_client_panel",
    "fit_kmeans",
    "fit_gmm",
    "assign_segments",
    "fit_drivers",
    "get_feature_importance",
    "build_profiles",
    "get_playbook",
]
