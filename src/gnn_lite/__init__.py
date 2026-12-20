"""gnn_lite: graph neural networks from first principles, NumPy only."""

from .baselines import label_propagation
from .data import homophily, make_csbm, stratified_masks
from .experiments import oversmoothing_study, run_comparison
from .graph import Graph, dirichlet_energy, row_normalize, symmetric_normalize
from .models import GNNModel
from .train import accuracy, train_model

__all__ = [
    "GNNModel",
    "Graph",
    "accuracy",
    "dirichlet_energy",
    "homophily",
    "label_propagation",
    "make_csbm",
    "oversmoothing_study",
    "row_normalize",
    "run_comparison",
    "stratified_masks",
    "symmetric_normalize",
    "train_model",
]

__version__ = "0.1.0"
