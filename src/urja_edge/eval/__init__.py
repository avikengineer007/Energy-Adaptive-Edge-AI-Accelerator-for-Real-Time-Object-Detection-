"""Evaluation metrics, closed-loop runner, and Pareto plotting."""

from .metrics import EpisodeMetrics, compute_ap_at_iou, compute_map_50_95
from .plotting import plot_pareto_frontiers
from .runner import evaluate_controller

__all__ = [
    "EpisodeMetrics",
    "compute_ap_at_iou",
    "compute_map_50_95",
    "evaluate_controller",
    "plot_pareto_frontiers",
]
