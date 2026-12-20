# Research notes

This project re-implements, from first principles and with NumPy only, the
core ideas of graph neural networks for semi-supervised node classification.
No autograd framework is used: every gradient is derived and coded by hand
and verified against finite differences (`tests/test_layers_gradcheck.py`).

## Graph convolutional networks

Kipf & Welling (2017) derive the layer-wise propagation rule

```
H^(l+1) = sigma( D^-1/2 (A + I) D^-1/2 H^(l) W^(l) )
```

from a first-order approximation of spectral graph convolutions. Two details
matter in practice and are implemented exactly here:

- **Self-loops** (`A + I`) so a node's own features survive aggregation.
- **Symmetric normalization** (`D^-1/2 ... D^-1/2`) so high-degree nodes do
  not dominate the scale of the representations; the propagation matrix has
  eigenvalues in `[-1, 1]`, which keeps repeated application stable.

Training is *transductive* and *semi-supervised*: the loss is computed only
on the labelled nodes, but every node's features and edges participate in
propagation, so label information flows through the graph during training.

- Kipf, T. N. & Welling, M. (2017). *Semi-Supervised Classification with
  Graph Convolutional Networks.* ICLR. https://arxiv.org/abs/1609.02907

## GraphSAGE

Hamilton, Ying & Leskovec (2017) learn aggregator functions instead of a
fixed propagation rule. The mean aggregator variant implemented here computes
`[h_v || mean_{u in N(v)} h_u] W`: the node's own representation is kept
separate from the neighbour mean (concatenation), and neighbours are
averaged without self-loops or degree weighting on the receiving side. The
original paper targets *inductive* learning on unseen nodes/graphs via
neighbourhood sampling; here the same layer is used transductively so it can
be compared head-to-head with the GCN on one graph.

- Hamilton, W. L., Ying, R. & Leskovec, J. (2017). *Inductive Representation
  Learning on Large Graphs.* NeurIPS. https://arxiv.org/abs/1706.02216

## Attention (not implemented, for context)

Graph attention networks replace fixed normalization weights with learned
attention coefficients over neighbours, which helps when neighbours differ
in relevance (e.g. heterophilic graphs). This project deliberately keeps to
GCN + GraphSAGE-mean so the comparison isolates *normalization/concatenation*
choices; GAT is the natural next step.

- Veličković, P. et al. (2018). *Graph Attention Networks.* ICLR.
  https://arxiv.org/abs/1710.10903

## Synthetic data: contextual stochastic block model

Real benchmarks (Cora, Citeseer) entangle feature quality, homophily and
label noise. The contextual stochastic block model (CSBM) separates them:
edges follow a stochastic block model (Holland, Laskey & Leinhardt, 1983)
with in-class probability `p_in` and out-of-class `p_out`, while features
are Gaussian around class centres. Deshpande, Abbe & Montanari (2018) study
exactly this model and the thresholds at which graph structure, features, or
only their combination make the classes recoverable -- the regime this
project's defaults sit in (features alone: ~0.51 test accuracy; structure
alone via label propagation: ~0.92; both via GCN: ~0.96).

- Deshpande, Y., Abbe, E. & Montanari, A. (2018). *Contextual Stochastic
  Block Models.* NeurIPS. https://arxiv.org/abs/1809.02606
- Holland, P. W., Laskey, K. B. & Leinhardt, S. (1983). *Stochastic
  Blockmodels: First Steps.* Social Networks 5(2), 109-137.

## Oversmoothing

Li, Han & Wu (2018) show that GCN layers act as Laplacian smoothing: each
layer makes neighbouring representations more similar. A few layers help
(the receptive field grows), but many layers drive all embeddings toward a
degree-weighted constant, destroying class information -- *oversmoothing*.
The Dirichlet energy `trace(H^T L H)` quantifies this: it measures how much
adjacent representations differ, and repeated propagation decays it toward
zero. Our study reproduces the effect end-to-end: test accuracy peaks at
2-4 layers (0.957 / 0.981) and collapses at 16 layers (0.419, near the 1/3
chance level), while the propagation-only Dirichlet energy falls from
45,610.5 (step 0) to 18.57 (step 16).

- Li, Q., Han, Z. & Wu, X.-M. (2018). *Deeper Insights into Graph
  Convolutional Networks for Semi-Supervised Learning.* AAAI.
  https://arxiv.org/abs/1801.07606

## Label propagation baseline

The classical structure-only baseline iterates
`F <- alpha D^-1 (A + I) F + (1 - alpha) Y`, diffusing one-hot training
labels over the graph (Zhou et al., 2004). It has no learned parameters and
ignores features, which makes it the clean foil for the feature-only MLP.

- Zhou, D., Bousquet, O., Lal, T. N., Weston, J. & Schölkopf, B. (2004).
  *Learning with Local and Global Consistency.* Advances in Neural
  Information Processing Systems 16 (NeurIPS 2003).
