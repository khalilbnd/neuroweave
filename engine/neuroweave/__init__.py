"""NeuroWeave: a from-scratch NumPy neural network engine for sparse-connectivity research.

The public API is re-exported here for convenience. Every component is also importable
from its subpackage (for example ``neuroweave.layers.Dense``).
"""

from neuroweave.activations import ReLU, Sigmoid, Softmax, Tanh
from neuroweave.autograd import check_layer_gradients, check_model_gradients, numerical_gradient
from neuroweave.layers import Dense, Layer, Sequential, SparseDense
from neuroweave.losses import CrossEntropyLoss, Loss, MSELoss
from neuroweave.metrics import accuracy, confusion_matrix
from neuroweave.optimizers import SGD, Optimizer
from neuroweave.serialization import load_state, save_state
from neuroweave.tensor import Parameter, make_rng
from neuroweave.training import History, evaluate, fit

__version__ = "0.1.0.dev0"

__all__ = [
    "SGD",
    "CrossEntropyLoss",
    "Dense",
    "History",
    "Layer",
    "Loss",
    "MSELoss",
    "Optimizer",
    "Parameter",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "Softmax",
    "SparseDense",
    "Tanh",
    "__version__",
    "accuracy",
    "check_layer_gradients",
    "check_model_gradients",
    "confusion_matrix",
    "evaluate",
    "fit",
    "load_state",
    "make_rng",
    "numerical_gradient",
    "save_state",
]
