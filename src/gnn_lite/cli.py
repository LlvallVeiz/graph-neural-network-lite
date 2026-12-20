"""Command-line entry point: ``python -m gnn_lite.cli [--depth-study]``."""

from __future__ import annotations

import argparse

from .experiments import oversmoothing_study, run_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GCN from first principles (NumPy only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--depth-study", action="store_true",
                        help="also run the oversmoothing depth study")
    args = parser.parse_args(argv)

    comparison = run_comparison(seed=args.seed, epochs=args.epochs,
                                hidden_dim=args.hidden_dim)
    graph, masks = comparison["graph"], comparison["masks"]
    print(f"CSBM graph: {graph.n_nodes} nodes, {graph.n_edges} edges, "
          f"{graph.n_classes} classes, homophily {comparison['homophily']:.3f}")
    print(f"Split: {masks['train'].sum()} train / {masks['val'].sum()} val / "
          f"{masks['test'].sum()} test (semi-supervised, transductive)\n")
    print(f"{'model':<20}{'train':>8}{'val':>8}{'test':>8}")
    for name, metrics in comparison["results"].items():
        print(f"{name:<20}{metrics['train']:>8.3f}{metrics['val']:>8.3f}"
              f"{metrics['test']:>8.3f}")

    if args.depth_study:
        study = oversmoothing_study(seed=args.seed, epochs=args.epochs,
                                    hidden_dim=args.hidden_dim)
        print("\nOversmoothing study (trained GCNs):")
        print(f"{'depth':>6}{'val':>8}{'test':>8}{'embedding energy':>18}")
        for row in study["depth_results"]:
            print(f"{row['depth']:>6}{row['val_accuracy']:>8.3f}"
                  f"{row['test_accuracy']:>8.3f}{row['embedding_energy']:>18.2f}")
        energies = study["propagation_energies"]
        print(f"\nPropagation-only Dirichlet energy: step 0 = {energies[0]:.1f}, "
              f"step 4 = {energies[4]:.2f}, step 16 = {energies[16]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
