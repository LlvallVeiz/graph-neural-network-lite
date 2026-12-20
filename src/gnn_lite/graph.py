"""Graph container and adjacency-matrix utilities.

Everything here is dense NumPy. For the small synthetic graphs used in this
project (a few hundred nodes) dense matrices are simpler and fast enough, and
they make the linear algebra of graph convolution completely transparent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Graph:
    """An undirected, unweighted graph with node features and class labels.

    Attributes:
        adjacency: ``(n, n)`` symmetric 0/1 adjacency matrix (no self-loops).
        features: ``(n, d)`` node feature matrix.
        labels: ``(n,)`` integer class label per node.
    """

    adjacency: np.ndarray
    features: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        self.adjacency = np.asarray(self.adjacency, dtype=float)
        self.features = np.asarray(self.features, dtype=float)
        self.labels = np.asarray(self.labels, dtype=int)
        n = self.adjacency.shape[0]
        if self.adjacency.shape != (n, n):
            raise ValueError("adjacency must be square")
        if self.features.shape[0] != n or self.labels.shape != (n,):
            raise ValueError("features/labels must have one row per node")
        if not np.allclose(self.adjacency, self.adjacency.T):
            raise ValueError("adjacency must be symmetric (undirected graph)")

    @property
    def n_nodes(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of undirected edges (upper triangle only)."""
        return int(np.triu(self.adjacency, k=1).sum())

    @property
    def n_classes(self) -> int:
        return int(self.labels.max()) + 1

    @property
    def degrees(self) -> np.ndarray:
        return self.adjacency.sum(axis=1)


def add_self_loops(adjacency: np.ndarray) -> np.ndarray:
    """Return ``A + I`` (Kipf & Welling add self-loops before normalizing)."""
    return adjacency + np.eye(adjacency.shape[0])


def symmetric_normalize(adjacency: np.ndarray, add_self: bool = True) -> np.ndarray:
    """Return ``D^-1/2 (A + I) D^-1/2``, the GCN propagation matrix.

    Symmetric normalization keeps the spectrum bounded (eigenvalues in
    ``[-1, 1]``), so repeated propagation neither explodes nor vanishes purely
    from degree imbalance: high-degree nodes are down-weighted on both sides.
    """
    a = add_self_loops(adjacency) if add_self else adjacency.astype(float)
    degree = a.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    d_mat = np.diag(d_inv_sqrt)
    return d_mat @ a @ d_mat


def row_normalize(adjacency: np.ndarray, add_self: bool = False) -> np.ndarray:
    """Return ``D^-1 A`` so each row is a mean over neighbours.

    Isolated nodes (degree 0, only possible without self-loops) get an
    all-zero row instead of NaNs.
    """
    a = add_self_loops(adjacency) if add_self else adjacency.astype(float)
    degree = a.sum(axis=1, keepdims=True)
    return np.divide(a, degree, out=np.zeros_like(a), where=degree > 0)


def normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Return ``L_sym = I - D^-1/2 A D^-1/2`` (no self-loops added)."""
    return np.eye(adjacency.shape[0]) - symmetric_normalize(adjacency, add_self=False)


def dirichlet_energy(embeddings: np.ndarray, adjacency: np.ndarray) -> float:
    """Dirichlet energy ``trace(H^T L H) = 0.5 * sum_ij A_ij ||h_i - h_j||^2``.

    It measures how much neighbouring node representations differ. Repeated
    graph propagation drives it toward zero -- the quantitative signature of
    *oversmoothing*, where all node embeddings become indistinguishable.
    """
    h = np.asarray(embeddings, dtype=float)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    return float(np.trace(h.T @ laplacian @ h))
