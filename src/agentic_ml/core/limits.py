"""Memory limits that every learner works under in the 3 GB sandbox.

ADRs 0010 and 0016 set them. FLAML gets them through `flaml_memory_settings`, and the ML
core's model tools must apply the same ones, so agents and FLAML work under one set of limits.
"""

from __future__ import annotations

MODEL_BYTES = 256 * 2**20  # largest model by FLAML's size estimate, for a binary target
LGBM_HISTOGRAM_MB = 512  # LightGBM's histogram cache (`histogram_pool_size`)
XGB_HISTOGRAM_BYTES = 512 * 2**20  # XGBoost's histogram cache, through `max_cached_hist_node`
XGB_MAX_BIN = 256  # XGBoost's default bins per feature
HISTOGRAM_ENTRY_BYTES = 16  # one bin: a gradient and a hessian, as doubles


def trees_per_round(n_classes: int) -> int:
    """Boosting grows one tree a round for a binary target, and one per class otherwise."""
    return 1 if n_classes == 2 else n_classes


def max_model_bytes(n_classes: int) -> float:
    """FLAML's `mem_thres`: its size estimate counts only one tree per round."""
    return MODEL_BYTES / trees_per_round(n_classes)


def tree_model_bytes(leaves: int, trees: int) -> float:
    """FLAML's size estimate for tree models (`LGBMEstimator.size`): 56 bytes a leaf. The tools
    use the same formula and threshold, so they refuse what FLAML's search would skip."""
    return (7 * leaves - 3) * trees * 8.0


def xgb_max_cached_nodes(n_features: int) -> int:
    """How many nodes' histograms fit in XGBoost's cache, with full bins on every feature."""
    return max(1, XGB_HISTOGRAM_BYTES // (n_features * XGB_MAX_BIN * HISTOGRAM_ENTRY_BYTES))
