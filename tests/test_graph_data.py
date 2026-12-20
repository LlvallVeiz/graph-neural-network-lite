"""Tests for graph utilities and CSBM data generation."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_lite.data import homophily, make_csbm, stratified_masks
from gnn_lite.graph import (
    Graph,
    dirichlet_energy,
    row_normalize,
    symmetric_normalize,
)


class TestNormalization(unittest.TestCase):
    def setUp(self):
        # Path graph 0-1-2 plus an isolated node 3.
        self.adjacency = np.array([
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
        ], dtype=float)

    def test_symmetric_normalize_is_symmetric_and_bounded(self):
        a_hat = symmetric_normalize(self.adjacency)
        self.assertTrue(np.allclose(a_hat, a_hat.T))
        eigenvalues = np.linalg.eigvalsh(a_hat)
        self.assertLessEqual(np.abs(eigenvalues).max(), 1.0 + 1e-9)

    def test_symmetric_normalize_self_loop_weight(self):
        # Node 3 is isolated: with a self-loop its only weight is 1.
        a_hat = symmetric_normalize(self.adjacency)
        self.assertAlmostEqual(a_hat[3, 3], 1.0)
        # Node 1 has degree 2 (+self = 3), node 0 degree 1 (+self = 2):
        # A_hat[0,1] = 1/sqrt(2*3).
        self.assertAlmostEqual(a_hat[0, 1], 1.0 / np.sqrt(6.0))

    def test_row_normalize_rows_sum_to_one_or_zero(self):
        a_row = row_normalize(self.adjacency)
        np.testing.assert_allclose(a_row.sum(axis=1), [1.0, 1.0, 1.0, 0.0])
        a_row_self = row_normalize(self.adjacency, add_self=True)
        np.testing.assert_allclose(a_row_self.sum(axis=1), np.ones(4))

    def test_dirichlet_energy_zero_for_constant_signal(self):
        constant = np.ones((4, 3))
        self.assertAlmostEqual(dirichlet_energy(constant, self.adjacency), 0.0)

    def test_dirichlet_energy_matches_pairwise_definition(self):
        rng = np.random.default_rng(0)
        h = rng.standard_normal((4, 5))
        pairwise = 0.0
        for i in range(4):
            for j in range(4):
                pairwise += self.adjacency[i, j] * np.sum((h[i] - h[j]) ** 2)
        self.assertAlmostEqual(dirichlet_energy(h, self.adjacency), 0.5 * pairwise)

    def test_propagation_reduces_dirichlet_energy(self):
        graph = make_csbm(seed=42)
        a_hat = symmetric_normalize(graph.adjacency)
        energies, h = [], graph.features
        for _ in range(9):
            energies.append(dirichlet_energy(h, graph.adjacency))
            h = a_hat @ h
        self.assertTrue(all(b < a for a, b in zip(energies, energies[1:])))
        self.assertLess(energies[-1], 0.01 * energies[0])


class TestCSBM(unittest.TestCase):
    def test_shapes_and_balance(self):
        graph = make_csbm(seed=42)
        self.assertEqual(graph.n_nodes, 300)
        self.assertEqual(graph.features.shape, (300, 16))
        counts = np.bincount(graph.labels)
        np.testing.assert_array_equal(counts, [100, 100, 100])
        self.assertTrue(np.allclose(graph.adjacency, graph.adjacency.T))
        self.assertEqual(np.trace(graph.adjacency), 0.0)  # no self-loops stored

    def test_strong_homophily(self):
        graph = make_csbm(seed=42)
        self.assertGreater(homophily(graph), 0.7)

    def test_deterministic_per_seed(self):
        a, b = make_csbm(seed=7), make_csbm(seed=7)
        np.testing.assert_array_equal(a.adjacency, b.adjacency)
        np.testing.assert_array_equal(a.features, b.features)
        c = make_csbm(seed=8)
        self.assertFalse(np.array_equal(a.adjacency, c.adjacency))

    def test_graph_validation_rejects_asymmetry(self):
        with self.assertRaises(ValueError):
            Graph(np.array([[0, 1], [0, 0]], dtype=float),
                  np.zeros((2, 3)), np.array([0, 1]))


class TestMasks(unittest.TestCase):
    def test_masks_disjoint_cover_and_stratified(self):
        graph = make_csbm(seed=42)
        masks = stratified_masks(graph.labels, seed=42)
        total = masks["train"].astype(int) + masks["val"] + masks["test"]
        np.testing.assert_array_equal(total, np.ones(300, dtype=int))
        self.assertEqual(int(masks["train"].sum()), 30)
        self.assertEqual(int(masks["val"].sum()), 60)
        self.assertEqual(int(masks["test"].sum()), 210)
        for cls in range(3):
            self.assertEqual(int((masks["train"] & (graph.labels == cls)).sum()), 10)


if __name__ == "__main__":
    unittest.main()
