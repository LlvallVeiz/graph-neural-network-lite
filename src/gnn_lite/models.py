"""Stacked GCN / GraphSAGE / MLP models for semi-supervised node classification."""

from __future__ import annotations

import copy

import numpy as np

from .graph import Graph
from .layers import GCNLayer, LinearLayer, SAGELayer, relu, relu_grad

_LAYER_TYPES = {"gcn": GCNLayer, "sage": SAGELayer, "mlp": LinearLayer}


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def masked_cross_entropy(
    logits: np.ndarray, labels: np.ndarray, mask: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean cross-entropy over masked nodes only, plus d(loss)/d(logits).

    Unlabelled (val/test) nodes contribute no loss -- but their features and
    edges still shape the embeddings through propagation. That is the whole
    point of semi-supervised, transductive node classification.
    """
    probs = softmax(logits)
    n_masked = int(mask.sum())
    loss = -float(np.log(np.maximum(probs[mask, labels[mask]], 1e-12)).mean())
    dlogits = np.zeros_like(logits)
    grad = probs.copy()
    grad[np.arange(len(labels)), labels] -= 1.0
    dlogits[mask] = grad[mask] / n_masked
    return loss, dlogits


class GNNModel:
    """A stack of graph (or linear) layers with ReLU between them.

    Args:
        kind: ``"gcn"``, ``"sage"`` or ``"mlp"`` (graph-blind baseline).
        in_dim: node feature dimension.
        hidden_dim: width of hidden layers.
        n_classes: number of output classes.
        num_layers: total layers including the output layer. ``2`` is the
            classic Kipf & Welling setup; larger values are used by the
            oversmoothing study.
        seed: RNG seed for weight initialization.
    """

    def __init__(
        self,
        kind: str,
        in_dim: int,
        hidden_dim: int,
        n_classes: int,
        num_layers: int = 2,
        seed: int = 42,
    ) -> None:
        if kind not in _LAYER_TYPES:
            raise ValueError(f"kind must be one of {sorted(_LAYER_TYPES)}, got {kind!r}")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.kind = kind
        rng = np.random.default_rng(seed)
        layer_cls = _LAYER_TYPES[kind]
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [n_classes]
        if num_layers == 1:
            dims = [in_dim, n_classes]
        self.layers = [layer_cls(dims[i], dims[i + 1], rng) for i in range(num_layers)]
        self._pre_activations: list[np.ndarray] = []
        self.embedding: np.ndarray | None = None

    def forward(self, features: np.ndarray, prop: np.ndarray | None) -> np.ndarray:
        """Return class logits for every node; caches state for ``backward``."""
        h = features
        self._pre_activations = []
        for i, layer in enumerate(self.layers):
            z = layer.forward(h, prop)
            self._pre_activations.append(z)
            if i < len(self.layers) - 1:
                h = relu(z)
                self.embedding = h
            else:
                h = z
        if len(self.layers) == 1:
            self.embedding = h
        return h

    def backward(self, dlogits: np.ndarray) -> None:
        dz = dlogits
        for i in reversed(range(len(self.layers))):
            dh = self.layers[i].backward(dz)
            if i > 0:
                dz = dh * relu_grad(self._pre_activations[i - 1])

    def loss_and_grads(
        self,
        graph: Graph,
        masks: dict[str, np.ndarray],
        prop: np.ndarray | None,
        weight_decay: float = 5e-4,
    ) -> tuple[float, np.ndarray]:
        """Forward + masked CE loss + L2 on weights; fills layer gradients."""
        logits = self.forward(graph.features, prop)
        loss, dlogits = masked_cross_entropy(logits, graph.labels, masks["train"])
        self.backward(dlogits)
        for layer in self.layers:
            loss += 0.5 * weight_decay * float(np.sum(layer.W**2))
            layer.dW = layer.dW + weight_decay * layer.W
        return loss, logits

    def params(self) -> list[np.ndarray]:
        return [p for layer in self.layers for p in layer.params()]

    def grads(self) -> list[np.ndarray]:
        return [g for layer in self.layers for g in layer.grads()]

    def get_state(self) -> list[np.ndarray]:
        return copy.deepcopy(self.params())

    def set_state(self, state: list[np.ndarray]) -> None:
        for param, value in zip(self.params(), state):
            param[...] = value
