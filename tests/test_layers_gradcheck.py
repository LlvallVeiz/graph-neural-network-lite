"""Finite-difference gradient checks for the hand-written layer backprop.

For each layer we define a scalar loss ``L = sum(Z * G)`` with a fixed random
upstream ``G``; the analytic gradients from ``backward(G)`` must match central
finite differences of ``L`` w.r.t. W, b and the input H.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_lite.data import make_csbm
from gnn_lite.graph import row_normalize, symmetric_normalize
from gnn_lite.layers import GCNLayer, LinearLayer, SAGELayer
from gnn_lite.models import GNNModel, masked_cross_entropy


def numeric_grad(scalar_fn, array, eps=1e-6):
    grad = np.zeros_like(array)
    it = np.nditer(array, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        original = array[idx]
        array[idx] = original + eps
        plus = scalar_fn()
        array[idx] = original - eps
        minus = scalar_fn()
        array[idx] = original
        grad[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


class TestLayerGradcheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        graph = make_csbm(n_nodes=24, n_classes=3, feature_dim=6, seed=3)
        self.h = self.rng.standard_normal((24, 6))
        self.upstream = self.rng.standard_normal((24, 4))
        self.a_hat = symmetric_normalize(graph.adjacency)
        self.a_row = row_normalize(graph.adjacency)

    def _check(self, layer, prop):
        def scalar():
            return float(np.sum(layer.forward(self.h, prop) * self.upstream))

        layer.forward(self.h, prop)
        dh_analytic = layer.backward(self.upstream)
        for analytic, array in ((layer.dW, layer.W), (layer.db, layer.b),
                                (dh_analytic, self.h)):
            numeric = numeric_grad(scalar, array)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)

    def test_gcn_layer_gradients(self):
        self._check(GCNLayer(6, 4, np.random.default_rng(1)), self.a_hat)

    def test_sage_layer_gradients(self):
        self._check(SAGELayer(6, 4, np.random.default_rng(1)), self.a_row)

    def test_linear_layer_gradients(self):
        self._check(LinearLayer(6, 4, np.random.default_rng(1)), None)


class TestModelGradcheck(unittest.TestCase):
    """End-to-end check: masked CE loss gradients through a 2-layer GCN."""

    def test_gcn_loss_gradients(self):
        graph = make_csbm(n_nodes=30, n_classes=3, feature_dim=8, seed=5)
        a_hat = symmetric_normalize(graph.adjacency)
        mask = np.zeros(30, dtype=bool)
        mask[:9] = True
        model = GNNModel("gcn", 8, 5, 3, num_layers=2, seed=5)

        def scalar():
            logits = model.forward(graph.features, a_hat)
            loss, _ = masked_cross_entropy(logits, graph.labels, mask)
            return loss

        logits = model.forward(graph.features, a_hat)
        _, dlogits = masked_cross_entropy(logits, graph.labels, mask)
        model.backward(dlogits)
        # Check every parameter tensor (small model, so this is cheap).
        for layer in model.layers:
            for analytic, array in ((layer.dW, layer.W), (layer.db, layer.b)):
                numeric = numeric_grad(scalar, array)
                np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)

    def test_masked_loss_ignores_unlabelled_nodes(self):
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((10, 3))
        labels = rng.integers(0, 3, size=10)
        mask = np.zeros(10, dtype=bool)
        mask[:4] = True
        loss_a, grad_a = masked_cross_entropy(logits, labels, mask)
        changed = logits.copy()
        changed[4:] += 100.0  # unlabelled rows must not affect the loss
        loss_b, grad_b = masked_cross_entropy(changed, labels, mask)
        self.assertAlmostEqual(loss_a, loss_b)
        np.testing.assert_array_equal(grad_a[4:], np.zeros((6, 3)))
        np.testing.assert_allclose(grad_a[:4], grad_b[:4])


if __name__ == "__main__":
    unittest.main()
