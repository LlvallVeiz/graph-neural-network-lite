"""Reproducible experiments: model comparison and the oversmoothing study."""

from __future__ import annotations

import numpy as np

from .baselines import label_propagation
from .data import homophily, make_csbm, stratified_masks
from .graph import Graph, dirichlet_energy, row_normalize, symmetric_normalize
from .models import GNNModel
from .train import accuracy, train_model


def prepare(seed: int = 42) -> tuple[Graph, dict[str, np.ndarray], dict[str, np.ndarray | None]]:
    """Build the default CSBM graph, masks and per-model propagation matrices."""
    graph = make_csbm(seed=seed)
    masks = stratified_masks(graph.labels, seed=seed)
    props: dict[str, np.ndarray | None] = {
        "gcn": symmetric_normalize(graph.adjacency),
        "sage": row_normalize(graph.adjacency),
        "mlp": None,
    }
    return graph, masks, props


def run_comparison(seed: int = 42, epochs: int = 300, hidden_dim: int = 32) -> dict:
    """Train GCN vs GraphSAGE vs MLP vs label propagation on the same split."""
    graph, masks, props = prepare(seed)
    results: dict[str, dict[str, float]] = {}
    details: dict[str, dict] = {}

    for kind, name in (("gcn", "GCN"), ("sage", "GraphSAGE-mean"), ("mlp", "MLP (no graph)")):
        model = GNNModel(kind, graph.features.shape[1], hidden_dim,
                         graph.n_classes, num_layers=2, seed=seed)
        outcome = train_model(model, graph, masks, props[kind], epochs=epochs)
        results[name] = outcome["metrics"]
        details[name] = outcome

    scores = label_propagation(graph, masks["train"])
    results["Label propagation"] = {
        split: accuracy(scores, graph.labels, masks[split])
        for split in ("train", "val", "test")
    }
    details["Label propagation"] = {"logits": scores}

    return {
        "graph": graph,
        "masks": masks,
        "homophily": homophily(graph),
        "results": results,
        "details": details,
    }


def oversmoothing_study(
    seed: int = 42,
    epochs: int = 300,
    hidden_dim: int = 32,
    depths: tuple[int, ...] = (1, 2, 4, 8, 16),
    propagation_steps: int = 16,
) -> dict:
    """Measure how depth destroys node distinguishability (oversmoothing).

    Two views of the same phenomenon:

    * *Propagation only*: apply the GCN propagation matrix repeatedly to the
      raw features and watch the Dirichlet energy decay toward zero.
    * *Trained GCNs*: train models of increasing depth and record test
      accuracy plus the Dirichlet energy of the learned embedding.
    """
    graph, masks, props = prepare(seed)
    a_hat = props["gcn"]
    assert a_hat is not None

    energies, h = [], graph.features
    for _ in range(propagation_steps + 1):
        energies.append(dirichlet_energy(h, graph.adjacency))
        h = a_hat @ h

    depth_results = []
    for depth in depths:
        model = GNNModel("gcn", graph.features.shape[1], hidden_dim,
                         graph.n_classes, num_layers=depth, seed=seed)
        outcome = train_model(model, graph, masks, a_hat, epochs=epochs)
        depth_results.append({
            "depth": depth,
            "test_accuracy": outcome["metrics"]["test"],
            "val_accuracy": outcome["metrics"]["val"],
            "embedding_energy": dirichlet_energy(outcome["embedding"], graph.adjacency),
        })

    return {
        "propagation_energies": energies,
        "depth_results": depth_results,
        "feature_energy": energies[0],
    }
