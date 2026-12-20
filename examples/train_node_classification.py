"""Train GCN / GraphSAGE / MLP / label propagation and (optionally) plot results.

Usage:
    python examples/train_node_classification.py [--preview assets/preview.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_lite.experiments import oversmoothing_study, run_comparison  # noqa: E402
from gnn_lite.graph import normalized_laplacian  # noqa: E402


def spectral_layout(adjacency: np.ndarray) -> np.ndarray:
    """2-D layout from the 2nd/3rd eigenvectors of the normalized Laplacian."""
    _, vectors = np.linalg.eigh(normalized_laplacian(adjacency))
    return vectors[:, 1:3]


def save_preview(path: Path, comparison: dict, study: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph, masks = comparison["graph"], comparison["masks"]
    gcn_logits = comparison["details"]["GCN"]["logits"]
    predictions = np.argmax(gcn_logits, axis=1)
    layout = spectral_layout(graph.adjacency)
    rows, cols = np.nonzero(np.triu(graph.adjacency, k=1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Graph neural networks from scratch (NumPy) -- CSBM node classification",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    for i, j in zip(rows, cols):
        ax.plot(layout[[i, j], 0], layout[[i, j], 1], color="#cccccc",
                linewidth=0.3, zorder=1)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#4c78a8", "#e45756", "#54a24b"])
    scatter = ax.scatter(layout[:, 0], layout[:, 1], c=graph.labels, cmap=cmap, vmin=0, vmax=2,
                         s=14, zorder=2, edgecolors="none")
    wrong = predictions != graph.labels
    ax.scatter(layout[wrong, 0], layout[wrong, 1], facecolors="none",
               edgecolors="red", s=55, linewidths=0.9, zorder=3,
               label=f"GCN errors ({wrong.sum()})")
    ax.set_title("Graph, colour = true class", fontsize=11)
    ax.legend(loc="best", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(scatter, ax=ax, ticks=[0, 1, 2], shrink=0.8, label="class")

    ax = axes[1]
    names = list(comparison["results"])
    test_acc = [comparison["results"][n]["test"] for n in names]
    palette = {"GCN": "#f58518", "GraphSAGE-mean": "#4c78a8",
               "MLP (no graph)": "#bab0ac", "Label propagation": "#54a24b"}
    bars = ax.barh(names[::-1], test_acc[::-1],
                   color=[palette[n] for n in names[::-1]])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("test accuracy (210 nodes, 30 labelled for training)")
    ax.set_title("Features vs structure vs both")
    for bar, value in zip(bars, test_acc[::-1]):
        ax.text(value + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}", va="center", fontsize=9)

    ax = axes[2]
    depths = [r["depth"] for r in study["depth_results"]]
    accs = [r["test_accuracy"] for r in study["depth_results"]]
    ax.plot(depths, accs, "o-", color="#f58518", label="trained GCN test acc.")
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths, [str(d) for d in depths])
    ax.set_xlabel("GCN depth (layers)")
    ax.set_ylabel("test accuracy", color="#f58518")
    ax.set_ylim(0.25, 1.05)
    twin = ax.twinx()
    steps = np.arange(len(study["propagation_energies"]))
    twin.semilogy(steps, study["propagation_energies"], "s--", color="#4c78a8",
                  markersize=3, label="Dirichlet energy of A_hat^k X")
    twin.set_ylabel("Dirichlet energy (log scale)", color="#4c78a8")
    ax.set_title("Oversmoothing: deeper is not better")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Preview written to {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--preview", type=Path, default=None,
                        help="also save the 3-panel preview figure to this path")
    args = parser.parse_args()

    comparison = run_comparison(seed=args.seed, epochs=args.epochs)
    graph, masks = comparison["graph"], comparison["masks"]
    print(f"CSBM graph: {graph.n_nodes} nodes, {graph.n_edges} edges, "
          f"homophily {comparison['homophily']:.3f}")
    print(f"Split: {masks['train'].sum()} train / {masks['val'].sum()} val / "
          f"{masks['test'].sum()} test\n")
    print(f"{'model':<20}{'train':>8}{'val':>8}{'test':>8}")
    for name, metrics in comparison["results"].items():
        print(f"{name:<20}{metrics['train']:>8.3f}{metrics['val']:>8.3f}"
              f"{metrics['test']:>8.3f}")

    study = oversmoothing_study(seed=args.seed, epochs=args.epochs)
    print("\nGCN depth study:")
    for row in study["depth_results"]:
        print(f"  depth {row['depth']:>2}: val {row['val_accuracy']:.3f}  "
              f"test {row['test_accuracy']:.3f}  "
              f"embedding energy {row['embedding_energy']:.1f}")
    energies = study["propagation_energies"]
    print(f"Propagation-only Dirichlet energy: step 0 = {energies[0]:.1f}, "
          f"step 4 = {energies[4]:.2f}, step 16 = {energies[16]:.4f}")

    if args.preview is not None:
        save_preview(args.preview, comparison, study)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
