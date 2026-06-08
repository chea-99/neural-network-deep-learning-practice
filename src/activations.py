"""Activation functions used by the neural-network modules."""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute the sigmoid activation."""
    return 1 / (1 + np.exp(-z))


def relu(z: np.ndarray) -> np.ndarray:
    """Compute the ReLU activation."""
    return np.maximum(0, z)


def sigmoid_backward(dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Backward step for sigmoid activation."""
    s = sigmoid(Z)
    return dA * s * (1 - s)


def relu_backward(dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Backward step for ReLU activation."""
    dZ = np.array(dA, copy=True)
    dZ[Z <= 0] = 0
    return dZ
