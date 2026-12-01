"""Per-pair order-loss terms: pair_mean / row_max_rest aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch


def aggregate_pair_terms(T: np.ndarray, up: np.ndarray) -> Dict[str, np.ndarray]:
    """Order loss under both aggregations from per-pair terms.

    Mirrors ``anti_adjacency_loss`` for a hard order with unit pair weights:
      * pair_mean:    sum of upstream terms / (N(N-1)/2)
      * row_max_rest: mean over nodes with >= 1 upstream node of
                      0.5 * max + 0.5 * mean(rest) (singleton = its value)

    Args:
        T, up: (..., N, N) terms and 0/1 upstream support, residual-by-source.

    Returns dict with ``pair_mean``, ``row_max_rest`` (shape ...) and per-node
    ``row_max``, ``row_mean``, ``row_score``, ``row_count`` (shape ..., N);
    rows without support are NaN.
    """
    T = np.asarray(T, float)
    up = np.asarray(up) > 0.5
    N = T.shape[-1]
    cnt = up.sum(-1)
    tot = np.where(up, T, 0.0).sum(-1)
    mx = np.where(up, T, -np.inf).max(-1)
    live = cnt > 0
    rest = (tot - np.where(live, mx, 0.0)) / np.maximum(cnt - 1, 1)
    score = np.where(cnt > 1, 0.5 * (mx + rest), tot)
    nan = lambda x: np.where(live, x, np.nan)
    return {
        "pair_mean": tot.sum(-1) / (N * (N - 1) / 2),
        "row_max_rest": np.where(live, score, 0.0).sum(-1) / np.maximum(live.sum(-1), 1),
        "row_max": nan(mx), "row_mean": nan(tot / np.maximum(cnt, 1)),
        "row_score": nan(score), "row_count": cnt,
    }
