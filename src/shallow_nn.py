"""A neural network with one hidden layer, implemented from scratch."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class ShallowNNResult:
    parameters: Dict[str, np.ndarray]
    costs: List[float]
    train_accuracy: float


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def layer_sizes(X: np.ndarray, Y: np.ndarray, n_h: int = 4) -> Tuple[int, int, int]:
    return X.shape[0], n_h, Y.shape[0]


def initialize_parameters(n_x: int, n_h: int, n_y: int, seed: int = 2) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((n_h, n_x)) * 0.01,
        "b1": np.zeros((n_h, 1)),
        "W2": rng.standard_normal((n_y, n_h)) * 0.01,
        "b2": np.zeros((n_y, 1)),
    }


def forward_propagation(X: np.ndarray, parameters: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    W1, b1 = parameters["W1"], parameters["b1"]
    W2, b2 = parameters["W2"], parameters["b2"]

    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache


def compute_cost(A2: np.ndarray, Y: np.ndarray) -> float:
    m = Y.shape[1]
    cost = -np.sum(Y * np.log(A2 + 1e-8) + (1 - Y) * np.log(1 - A2 + 1e-8)) / m
    return float(np.squeeze(cost))


def backward_propagation(
    parameters: Dict[str, np.ndarray],
    cache: Dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
) -> Dict[str, np.ndarray]:
    m = X.shape[1]
    W2 = parameters["W2"]
    A1, A2 = cache["A1"], cache["A2"]

    dZ2 = A2 - Y
    dW2 = np.dot(dZ2, A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m
    dZ1 = np.dot(W2.T, dZ2) * (1 - np.power(A1, 2))
    dW1 = np.dot(dZ1, X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


def update_parameters(
    parameters: Dict[str, np.ndarray],
    grads: Dict[str, np.ndarray],
    learning_rate: float = 1.2,
) -> Dict[str, np.ndarray]:
    for layer in [1, 2]:
        parameters[f"W{layer}"] -= learning_rate * grads[f"dW{layer}"]
        parameters[f"b{layer}"] -= learning_rate * grads[f"db{layer}"]
    return parameters


def predict(parameters: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    A2, _ = forward_propagation(X, parameters)
    return (A2 > 0.5).astype(int)


def train_model(
    X: np.ndarray,
    Y: np.ndarray,
    n_h: int = 4,
    num_iterations: int = 10000,
    learning_rate: float = 1.2,
    print_cost: bool = False,
) -> ShallowNNResult:
    n_x, n_h, n_y = layer_sizes(X, Y, n_h)
    parameters = initialize_parameters(n_x, n_h, n_y)
    costs = []

    for i in range(num_iterations):
        A2, cache = forward_propagation(X, parameters)
        cost = compute_cost(A2, Y)
        grads = backward_propagation(parameters, cache, X, Y)
        parameters = update_parameters(parameters, grads, learning_rate)

        if i % 1000 == 0:
            costs.append(cost)
            if print_cost:
                print(f"Cost after iteration {i}: {cost:.6f}")

    y_pred = predict(parameters, X)
    train_accuracy = float(100 - np.mean(np.abs(y_pred - Y)) * 100)
    return ShallowNNResult(parameters, costs, train_accuracy)
