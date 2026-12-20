# graph-neural-network-lite

**Graph neural networks from first principles — GCN and GraphSAGE-mean implemented in pure NumPy with hand-derived backpropagation (verified by finite-difference gradient checks), applied to semi-supervised node classification, with a measured oversmoothing study.** No PyTorch, no TensorFlow, no scikit-learn: adjacency normalization, message passing, Adam, and the training loop are all written from scratch so every equation in the papers maps to visible code.

Keywords: graph neural network, GCN, GraphSAGE, node classification, semi-supervised learning, message passing, oversmoothing, Dirichlet energy, stochastic block model, NumPy, machine learning from scratch.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

![Preview](assets/preview.png)

*Left: the synthetic graph (spectral layout), coloured by true class, red rings = the GCN's 9 errors out of 300 nodes. Centre: test accuracy of features-only vs structure-only vs combined models. Right: accuracy vs GCN depth and the Dirichlet-energy decay that explains the collapse. Generated from the actual seed-42 run by `examples/train_node_classification.py --preview assets/preview.png`.*

## The problem

Labelled data is expensive; graph structure is often free. In semi-supervised node classification only a few nodes are labelled (here: 30 of 300), but every node's features and edges are known. Can message passing over the graph turn weak per-node features into accurate predictions for the other 270 nodes — and how deep can the network go before repeated averaging destroys the very differences it needs?

## Results (actual run, seed 42)

Data: contextual stochastic block model — 300 nodes, 1,446 edges, 3 balanced classes, homophily 0.810, 16-dim Gaussian features (class centres `mu=1`, noise `sigma=1`). Split: 30 train / 60 validation / 210 test, stratified. Models: 2 layers, hidden dim 32, Adam lr 0.01, 300 full-batch epochs, best-validation checkpoint restored.

| Model | Signal used | Train | Val | Test |
|---|---|---:|---:|---:|
| **GCN** (Kipf & Welling) | features + structure | 1.000 | 1.000 | **0.957** |
| GraphSAGE-mean | features + structure | 1.000 | 0.900 | 0.781 |
| Label propagation | structure only | 1.000 | 0.933 | 0.924 |
| MLP (no graph) | features only | 0.933 | 0.567 | 0.510 |

Reading: features alone are weak (0.510, barely above the 1/3 chance level relative to the gap), structure alone is already strong (0.924), and the GCN's combination of both is best (0.957). GraphSAGE-mean underperforms the GCN here — its concatenation lets the model lean on each node's own noisy features, and the unweighted neighbour mean (no self-loops, no symmetric degree normalization) is a noisier aggregator on this graph.

### Oversmoothing: deeper is not better

| GCN depth | Val | Test | Trained-embedding Dirichlet energy |
|---:|---:|---:|---:|
| 1 | 0.850 | 0.805 | 10,646.1 |
| 2 | 1.000 | 0.957 | 10,679.6 |
| 4 | 1.000 | 0.981 | 150.8 |
| 8 | 0.783 | 0.833 | 15,204.8 |
| 16 | 0.417 | 0.419 | 187.6 |

Accuracy peaks at 2–4 layers (2–4 hop receptive field) and collapses toward chance at 16 layers. The mechanism is visible directly: applying the propagation matrix `D^-1/2 (A+I) D^-1/2` repeatedly to the raw features decays the Dirichlet energy `trace(H^T L H)` from **45,610.5** (step 0) to **134.44** (step 4) to **18.57** (step 16) — neighbouring representations become nearly identical, so there is nothing left to classify. (The trained-embedding energy is not monotone in depth because learned weight scale also affects it; the propagation-only curve is the clean measurement.)

## What's implemented

- **Graph utilities** — symmetric normalization `D^-1/2 (A+I) D^-1/2`, row normalization, normalized Laplacian, Dirichlet energy.
- **GCN layer** — `Z = A_hat H W + b` with manual backprop (`dW`, `db`, `dH` derived by hand).
- **GraphSAGE-mean layer** — `Z = [H || mean_neighbours] W + b`, manual backprop through the concatenation split.
- **MLP baseline** — identical architecture with linear layers, isolating the value of graph structure.
- **Label propagation baseline** — classical diffusion of one-hot training labels, no learned parameters.
- **CSBM data generator** — stochastic block model edges + Gaussian class features, stratified semi-supervised masks, homophily measurement.
- **Training** — masked cross-entropy (loss on labelled nodes only), L2 weight decay, Adam from scratch, best-validation checkpoint restore, deterministic seeds.
- **Experiments** — one-call model comparison and oversmoothing study (`gnn_lite.experiments`), CLI, and a 3-panel preview figure rendered from real outputs.

## Skills demonstrated

- Graph machine learning: message passing, spectral intuition, adjacency normalization, homophily, transductive semi-supervised learning
- Neural network internals: manual backpropagation, gradient checking with finite differences, Xavier initialization, Adam, weight decay, checkpoint selection
- Experimental design: controlled baselines (features-only / structure-only / both), held-out test evaluation, depth ablation, quantitative oversmoothing analysis via Dirichlet energy
- Scientific Python: NumPy linear algebra, dataclasses, typed APIs, `unittest` suite, reproducible seeded experiments, matplotlib visualization (spectral graph layout)

## Usage

```bash
pip install -r requirements.txt

# Model comparison + depth study + preview figure
python examples/train_node_classification.py --preview assets/preview.png

# Focused oversmoothing study
python examples/oversmoothing_study.py

# CLI (after `pip install .`, or with PYTHONPATH=src)
PYTHONPATH=src python -m gnn_lite.cli --depth-study

# Tests (gradient checks included)
python -m unittest discover -s tests -v
```

Example output (`python examples/train_node_classification.py`):

```
CSBM graph: 300 nodes, 1446 edges, homophily 0.810
Split: 30 train / 60 val / 210 test

model                  train     val    test
GCN                    1.000   1.000   0.957
GraphSAGE-mean         1.000   0.900   0.781
MLP (no graph)         0.933   0.567   0.510
Label propagation      1.000   0.933   0.924

GCN depth study:
  depth  1: val 0.850  test 0.805  embedding energy 10646.1
  depth  2: val 1.000  test 0.957  embedding energy 10679.6
  depth  4: val 1.000  test 0.981  embedding energy 150.8
  depth  8: val 0.783  test 0.833  embedding energy 15204.8
  depth 16: val 0.417  test 0.419  embedding energy 187.6
Propagation-only Dirichlet energy: step 0 = 45610.5, step 4 = 134.44, step 16 = 18.5663
```

## Project structure

```
src/gnn_lite/
  graph.py        Graph container, normalization, Dirichlet energy
  data.py         Contextual stochastic block model, masks, homophily
  layers.py       GCN / GraphSAGE-mean / Linear layers, manual backprop
  models.py       Stacked models, masked cross-entropy
  train.py        Adam + transductive training loop
  baselines.py    Label propagation
  experiments.py  Comparison + oversmoothing study
  cli.py          Command-line interface
examples/         Runnable demos (+ preview generation)
tests/            unittest suite with finite-difference gradient checks
docs/             RESEARCH.md (sources) and DESIGN.md (decisions, limitations)
assets/           preview.png from the actual run
```

## Background and limitations

Design rationale, equations and full citations (Kipf & Welling 2017; Hamilton et al. 2017; Veličković et al. 2018; Deshpande, Abbe & Montanari 2018; Li, Han & Wu 2018) are in [docs/RESEARCH.md](docs/RESEARCH.md); architecture decisions in [docs/DESIGN.md](docs/DESIGN.md).

Limitations, honestly: dense matrices only (O(n²) memory — a teaching-scale implementation, not a scalable GNN library); synthetic homophilic CSBM data, no real benchmark bundled; no attention, residual connections, dropout or normalization layers (the standard oversmoothing mitigations); GraphSAGE is used transductively rather than in its original inductive sampled form; results are a single seed/split, so small differences (e.g. depth 2 vs 4) should not be over-read.

## License

MIT — see [LICENSE](LICENSE).
