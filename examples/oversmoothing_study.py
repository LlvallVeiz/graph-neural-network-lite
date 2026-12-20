"""Focused oversmoothing study: propagation energy decay + accuracy vs depth.

Usage:
    python examples/oversmoothing_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_lite.experiments import oversmoothing_study  # noqa: E402


def main() -> int:
    study = oversmoothing_study()
    print("Dirichlet energy of A_hat^k X (propagation only, no learning):")
    for step, energy in enumerate(study["propagation_energies"]):
        if step in (0, 1, 2, 4, 8, 12, 16):
            print(f"  k = {step:>2}: {energy:12.4f}")
    print("\nTrained GCNs of increasing depth (same split, seed 42):")
    print(f"{'depth':>6}{'val':>8}{'test':>8}{'embedding energy':>18}")
    for row in study["depth_results"]:
        print(f"{row['depth']:>6}{row['val_accuracy']:>8.3f}"
              f"{row['test_accuracy']:>8.3f}{row['embedding_energy']:>18.2f}")
    print("\nReading: 2-4 layers (2-4 hop receptive field) work best. At 16 layers")
    print("repeated averaging makes node embeddings nearly identical")
    print("(oversmoothing) and accuracy collapses toward chance (1/3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
