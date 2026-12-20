"""Full-batch transductive training with Adam, implemented from scratch."""

from __future__ import annotations

import numpy as np

from .graph import Graph
from .models import GNNModel


def accuracy(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of masked nodes whose argmax score equals the true label."""
    predictions = np.argmax(scores, axis=1)
    return float(np.mean(predictions[mask] == labels[mask]))


class Adam:
    """Adam optimizer (Kingma & Ba, 2015) over a flat list of parameters."""

    def __init__(self, params: list[np.ndarray], lr: float = 0.01,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self._m = [np.zeros_like(p) for p in params]
        self._v = [np.zeros_like(p) for p in params]
        self._t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        self._t += 1
        for i, (param, grad) in enumerate(zip(params, grads)):
            self._m[i] = self.beta1 * self._m[i] + (1 - self.beta1) * grad
            self._v[i] = self.beta2 * self._v[i] + (1 - self.beta2) * grad**2
            m_hat = self._m[i] / (1 - self.beta1**self._t)
            v_hat = self._v[i] / (1 - self.beta2**self._t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train_model(
    model: GNNModel,
    graph: Graph,
    masks: dict[str, np.ndarray],
    prop: np.ndarray | None,
    epochs: int = 400,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
) -> dict:
    """Train full-batch; restore the weights with the best validation accuracy.

    Returns a dict with per-epoch ``history`` (train loss, val accuracy),
    final ``logits`` and train/val/test ``metrics`` from the restored model.
    """
    optimizer = Adam(model.params(), lr=lr)
    history = {"train_loss": [], "val_accuracy": []}
    best_val, best_state = -1.0, model.get_state()

    for _ in range(epochs):
        loss, logits = model.loss_and_grads(graph, masks, prop, weight_decay)
        optimizer.step(model.params(), model.grads())
        val_acc = accuracy(logits, graph.labels, masks["val"])
        history["train_loss"].append(loss)
        history["val_accuracy"].append(val_acc)
        if val_acc > best_val:
            best_val, best_state = val_acc, model.get_state()

    model.set_state(best_state)
    logits = model.forward(graph.features, prop)
    metrics = {
        split: accuracy(logits, graph.labels, masks[split])
        for split in ("train", "val", "test")
    }
    return {"history": history, "logits": logits, "metrics": metrics,
            "embedding": model.embedding}
