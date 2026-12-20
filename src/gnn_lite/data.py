"""Synthetic node-classification data: the contextual stochastic block model.

The contextual stochastic block model (CSBM) couples two signals:

* graph structure -- nodes connect with probability ``p_in`` inside their
  class and ``p_out`` across classes (the classic stochastic block model);
* node features -- each class has a Gaussian feature centre, so features
  alone carry *some* label information but are noisy.

That combination is exactly the semi-supervised setting GNNs are built for:
a feature-only model (MLP) sees weak evidence, label propagation sees only
structure, and a GCN can combine both.
"""

from __future__ import annotations

import numpy as np

from .graph import Graph


def make_csbm(
    n_nodes: int = 300,
    n_classes: int = 3,
    p_in: float = 0.08,
    p_out: float = 0.008,
    feature_dim: int = 16,
    mu: float = 1.0,
    sigma: float = 1.0,
    seed: int = 42,
) -> Graph:
    """Generate a balanced CSBM graph with Gaussian class-conditional features.

    Class centres are ``mu * e_k`` in the first ``n_classes`` feature
    dimensions; the remaining dimensions are pure noise. With the defaults
    (``mu=sigma=1``) features alone are only moderately informative, while
    the graph is strongly homophilic (expected in-class degree ~8 vs
    out-of-class degree ~1.6).
    """
    if feature_dim < n_classes:
        raise ValueError("feature_dim must be >= n_classes for the class centres")
    rng = np.random.default_rng(seed)

    labels = np.repeat(np.arange(n_classes), int(np.ceil(n_nodes / n_classes)))[:n_nodes]
    same_class = labels[:, None] == labels[None, :]
    probs = np.where(same_class, p_in, p_out)
    upper = np.triu(rng.random((n_nodes, n_nodes)) < probs, k=1)
    adjacency = (upper | upper.T).astype(float)

    centres = np.zeros((n_classes, feature_dim))
    centres[np.arange(n_classes), np.arange(n_classes)] = mu
    features = centres[labels] + sigma * rng.standard_normal((n_nodes, feature_dim))

    # Shuffle node order so class membership is not visible from the index.
    perm = rng.permutation(n_nodes)
    return Graph(adjacency[np.ix_(perm, perm)], features[perm], labels[perm])


def stratified_masks(
    labels: np.ndarray,
    train_frac: float = 0.10,
    val_frac: float = 0.20,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Split nodes into disjoint train/val/test boolean masks, per class.

    The default 10% train mask is the semi-supervised regime: only 30 of 300
    nodes are labelled for training, yet the model still sees every node's
    features and edges (transductive learning, as in Kipf & Welling).
    """
    rng = np.random.default_rng(seed)
    masks = {name: np.zeros(len(labels), dtype=bool) for name in ("train", "val", "test")}
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_train = max(1, int(round(train_frac * len(idx))))
        n_val = max(1, int(round(val_frac * len(idx))))
        masks["train"][idx[:n_train]] = True
        masks["val"][idx[n_train : n_train + n_val]] = True
        masks["test"][idx[n_train + n_val :]] = True
    return masks


def homophily(graph: Graph) -> float:
    """Fraction of edges whose endpoints share a label (1.0 = perfectly homophilic)."""
    rows, cols = np.nonzero(np.triu(graph.adjacency, k=1))
    if len(rows) == 0:
        return 0.0
    return float(np.mean(graph.labels[rows] == graph.labels[cols]))
