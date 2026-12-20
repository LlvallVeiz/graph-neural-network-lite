"""Behavioural tests: models learn, graph beats no-graph, depth collapses."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_lite.baselines import label_propagation
from gnn_lite.experiments import oversmoothing_study, prepare, run_comparison
from gnn_lite.models import GNNModel
from gnn_lite.train import accuracy, train_model


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.masks, cls.props = prepare(seed=42)

    def test_forward_shapes_all_kinds(self):
        for kind in ("gcn", "sage", "mlp"):
            model = GNNModel(kind, 16, 32, 3, num_layers=2, seed=42)
            logits = model.forward(self.graph.features, self.props[kind])
            self.assertEqual(logits.shape, (300, 3))

    def test_training_reduces_loss(self):
        model = GNNModel("gcn", 16, 32, 3, num_layers=2, seed=42)
        outcome = train_model(model, self.graph, self.masks, self.props["gcn"],
                              epochs=100)
        history = outcome["history"]["train_loss"]
        self.assertLess(history[-1], history[0])

    def test_gcn_beats_mlp_and_label_propagation_is_strong(self):
        comparison = run_comparison(seed=42, epochs=300)
        results = comparison["results"]
        self.assertGreater(results["GCN"]["test"], 0.90)
        self.assertGreater(results["GCN"]["test"],
                           results["MLP (no graph)"]["test"] + 0.25)
        self.assertGreater(results["Label propagation"]["test"], 0.85)
        self.assertGreater(results["GraphSAGE-mean"]["test"],
                           results["MLP (no graph)"]["test"])

    def test_label_propagation_recovers_train_labels(self):
        scores = label_propagation(self.graph, self.masks["train"])
        self.assertEqual(accuracy(scores, self.graph.labels, self.masks["train"]), 1.0)


class TestOversmoothing(unittest.TestCase):
    def test_depth_collapse_and_energy_decay(self):
        study = oversmoothing_study(seed=42, epochs=300)
        by_depth = {r["depth"]: r["test_accuracy"] for r in study["depth_results"]}
        self.assertGreater(by_depth[2], 0.90)
        # 16 layers: embeddings oversmooth, accuracy falls toward chance (1/3).
        self.assertLess(by_depth[16], by_depth[2] - 0.30)
        energies = study["propagation_energies"]
        self.assertLess(energies[16], 0.001 * energies[0])


if __name__ == "__main__":
    unittest.main()
