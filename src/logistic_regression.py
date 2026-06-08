"""Logistic regression implemented with a neural-network mindset."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class LogisticRegressionResult:
    weights: np.ndarray
    bias: float
    costs: List[float]
    train_accuracy: float
    test_accuracy: float | None = None


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def initialize_with_zeros(dim: int) -> Tuple[np.ndarray, float]:
    """Create a zero vector for weights and zero bias."""
    w = np.zeros((dim, 1))
    b = 0.0
    return w, b


def propagate(w: np.ndarray, b: float, X: np.ndarray, Y: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
    """Run forward and backward propagation for logistic regression."""
    m = X.shape[1]
    A = sigmoid(np.dot(w.T, X) + b)
    cost = -np.sum(Y * np.log(A + 1e-8) + (1 - Y) * np.log(1 - A + 1e-8)) / m

    dw = np.dot(X, (A - Y).T) / m
    db = float(np.sum(A - Y) / m)

    grads = {"dw": dw, "db": db}
    return grads, float(np.squeeze(cost))


def optimize(
    w: np.ndarray,
    b: float,
    X: np.ndarray,
    Y: np.ndarray,
    num_iterations: int = 2000,
    learning_rate: float = 0.005,
    print_cost: bool = False,
) -> Tuple[Dict[str, np.ndarray | float], Dict[str, np.ndarray], List[float]]:
    """Learn parameters using gradient descent."""
    costs = []

    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        w = w - learning_rate * grads["dw"]
        b = b - learning_rate * grads["db"]

        if i % 100 == 0:
            costs.append(cost)
            if print_cost:
                print(f"Cost after iteration {i}: {cost:.6f}")

    params = {"w": w, "b": b}
    return params, grads, costs


def predict(w: np.ndarray, b: float, X: np.ndarray) -> np.ndarray:
    """Predict class labels using learned parameters."""
    A = sigmoid(np.dot(w.T, X) + b)
    return (A > 0.5).astype(int)


def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(100 - np.mean(np.abs(y_pred - y_true)) * 100)


def train_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    Y_test: np.ndarray | None = None,
    num_iterations: int = 2000,
    learning_rate: float = 0.005,
    print_cost: bool = False,
) -> LogisticRegressionResult:
    """Train logistic regression and return results."""
    w, b = initialize_with_zeros(X_train.shape[0])
    params, _, costs = optimize(w, b, X_train, Y_train, num_iterations, learning_rate, print_cost)

    train_pred = predict(params["w"], params["b"], X_train)
    train_acc = accuracy(train_pred, Y_train)

    test_acc = None
    if X_test is not None and Y_test is not None:
        test_pred = predict(params["w"], params["b"], X_test)
        test_acc = accuracy(test_pred, Y_test)

    return LogisticRegressionResult(
        weights=params["w"],
        bias=float(params["b"]),
        costs=costs,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
    )
