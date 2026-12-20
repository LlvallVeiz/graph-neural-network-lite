# Design

## Layout

```
src/gnn_lite/
  graph.py       Graph container, adjacency normalization, Dirichlet energy
  data.py        Contextual stochastic block model + stratified masks
  layers.py      GCN / GraphSAGE-mean / Linear layers, manual backprop
  models.py      Stacked models, masked cross-entropy, parameter state
  train.py       Adam + full-batch transductive training, best-val restore
  baselines.py   Label propagation (structure-only baseline)
  experiments.py Model comparison + oversmoothing study (seeded, reusable)
  cli.py         python -m gnn_lite.cli [--depth-study]
examples/        Runnable demos; train_node_classification.py also renders
                 assets/preview.png from the actual run
tests/           unittest suite incl. finite-difference gradient checks
```

## Key decisions

- **Dense NumPy, no frameworks.** Graphs here have a few hundred nodes, so a
  dense `(n, n)` propagation matrix is fast enough and keeps every operation
  visible. This is a teaching/research implementation, not a scalable GNN
  library: memory grows as O(n^2) and there is no neighbourhood sampling,
  mini-batching, or sparse kernels.
- **Manual backprop, verified.** Each layer caches its forward inputs and
  implements `backward` analytically. `tests/test_layers_gradcheck.py`
  checks `dW`, `db` and `dH` for every layer type, plus the full 2-layer
  GCN loss, against central finite differences (rtol 1e-4).
- **One model class, three layer types.** `GNNModel(kind=...)` stacks GCN,
  GraphSAGE-mean or plain Linear layers, so the MLP baseline differs from
  the GCN *only* by ignoring the graph -- the comparison isolates the value
  of structure. Depth is a constructor argument, which is what makes the
  oversmoothing study a one-parameter sweep.
- **Transductive semi-supervised training.** Full-batch Adam on the masked
  cross-entropy (train nodes only) with L2 weight decay on weights, Xavier
  initialization, and restoration of the best-validation-accuracy weights.
  Defaults: 300 epochs, lr 0.01, weight decay 5e-4, hidden dim 32.
- **Deterministic by seed.** Data generation, masks and initialization all
  take explicit seeds (`numpy.random.default_rng`); the headline numbers in
  the README are the seed-42 run and reproduce exactly.
- **Honest metrics.** Accuracy is reported on a held-out test mask that
  never influences training or model selection (validation picks the
  checkpoint). The oversmoothing study reports both trained accuracy vs
  depth and the propagation-only Dirichlet energy, because the energy of a
  *trained* embedding also depends on learned weight scale and is not
  monotone in depth (see README) -- the propagation-only curve is the clean
  measurement of smoothing itself.

## Known limitations

- Synthetic CSBM data only; no real benchmark (Cora etc.) is bundled.
- Homophilic graphs only: with `p_out > p_in` (heterophily) plain GCN
  propagation hurts, and none of the models here handle that regime.
- No dropout, residual connections, normalization layers or attention --
  each is a known mitigation for oversmoothing and a natural extension.
- Single-graph transductive setting; GraphSAGE is not exercised in its
  original inductive, sampled-neighbourhood form.
