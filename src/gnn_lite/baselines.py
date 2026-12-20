"""Classical graph baseline: label propagation (no learned parameters)."""

from __future__ import annotations

import numpy as np

from .graph import Graph, row_normalize


def label_propagation(
    graph: Graph,
    train_mask: np.ndarray,
    alpha: float = 0.9,
    iterations: int = 100,
) -> np.ndarray:
    """Propagate one-hot train labels over the graph (Zhou et al., 2004).

    Iterates ``F <- alpha * D^-1 (A + I) F + (1 - alpha) Y`` where ``Y`` is
    the one-hot label matrix of the training nodes. It uses graph structure
    only -- node features are ignored -- which makes it the perfect foil for
    the MLP (features only) and the GCN (both).
    """
    prop = row_normalize(graph.adjacency, add_self=True)
    y = np.zeros((graph.n_nodes, graph.n_classes))
    y[train_mask, graph.labels[train_mask]] = 1.0
    scores = y.copy()
    for _ in range(iterations):
        scores = alpha * (prop @ scores) + (1.0 - alpha) * y
    return scores
