"""Graph convolution layers with hand-written backpropagation.

Each layer caches what it needs in ``forward`` and, given the upstream
gradient ``dZ``, produces ``dW``, ``db`` and the gradient w.r.t. its input.
The gradients are verified against central finite differences in
``tests/test_layers_gradcheck.py`` -- no autograd framework is involved.
"""

from __future__ import annotations

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def _xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


class _Layer:
    """Common parameter/gradient bookkeeping."""

    W: np.ndarray
    b: np.ndarray
    dW: np.ndarray
    db: np.ndarray

    def params(self) -> list[np.ndarray]:
        return [self.W, self.b]

    def grads(self) -> list[np.ndarray]:
        return [self.dW, self.db]


class GCNLayer(_Layer):
    """Kipf & Welling graph convolution: ``Z = A_hat @ H @ W + b``.

    ``A_hat`` is the symmetrically normalized adjacency with self-loops
    (see :func:`gnn_lite.graph.symmetric_normalize`). One layer mixes each
    node's features with its immediate neighbours'; stacking ``L`` layers
    gives every node a receptive field of ``L`` hops.
    """

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        self.W = _xavier(rng, in_dim, out_dim)
        self.b = np.zeros(out_dim)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._propagated: np.ndarray | None = None
        self._a_hat: np.ndarray | None = None

    def forward(self, h: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
        self._propagated = a_hat @ h
        self._a_hat = a_hat
        return self._propagated @ self.W + self.b

    def backward(self, dz: np.ndarray) -> np.ndarray:
        assert self._propagated is not None and self._a_hat is not None
        self.dW = self._propagated.T @ dz
        self.db = dz.sum(axis=0)
        return self._a_hat.T @ (dz @ self.W.T)


class SAGELayer(_Layer):
    """GraphSAGE-mean layer (Hamilton et al.): ``Z = [H || mean_neighbours] W + b``.

    Unlike the GCN, the node's own representation and the neighbour mean are
    kept separate (concatenated) and neighbours are averaged with the
    row-normalized adjacency *without* self-loops, so the model can learn
    how much to trust the node itself versus its neighbourhood.
    """

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        self.W = _xavier(rng, 2 * in_dim, out_dim)
        self.b = np.zeros(out_dim)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._concat: np.ndarray | None = None
        self._a_row: np.ndarray | None = None
        self._in_dim = in_dim

    def forward(self, h: np.ndarray, a_row: np.ndarray) -> np.ndarray:
        self._concat = np.concatenate([h, a_row @ h], axis=1)
        self._a_row = a_row
        return self._concat @ self.W + self.b

    def backward(self, dz: np.ndarray) -> np.ndarray:
        assert self._concat is not None and self._a_row is not None
        self.dW = self._concat.T @ dz
        self.db = dz.sum(axis=0)
        d_concat = dz @ self.W.T
        d_self = d_concat[:, : self._in_dim]
        d_neighbours = d_concat[:, self._in_dim :]
        return d_self + self._a_row.T @ d_neighbours


class LinearLayer(_Layer):
    """Plain ``Z = H @ W + b`` -- the MLP baseline that ignores the graph."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator) -> None:
        self.W = _xavier(rng, in_dim, out_dim)
        self.b = np.zeros(out_dim)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._h: np.ndarray | None = None

    def forward(self, h: np.ndarray, _prop: np.ndarray | None = None) -> np.ndarray:
        self._h = h
        return h @ self.W + self.b

    def backward(self, dz: np.ndarray) -> np.ndarray:
        assert self._h is not None
        self.dW = self._h.T @ dz
        self.db = dz.sum(axis=0)
        return dz @ self.W.T
